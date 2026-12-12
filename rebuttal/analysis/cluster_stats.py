"""Composition-clustered CPU reanalysis for rebuttal A1.

The script reads frozen results only.  It never imports the training code or a
GPU framework.  The independent unit for composition comparisons is the exact
support-pattern count vector; seed and data-realization records remain nested
inside that unit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

# Set numerical-library worker counts before importing NumPy/SciPy.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "rebuttal" / "results"
INPUTS = {
    "v1": ROOT / "supplementary" / "data" / "decisive_parity" / "parity_decisive.json",
    "headline": ROOT / "supplementary" / "data" / "decisive_parity_v2" / "parity_decisive_v2.json",
    "dense": ROOT / "supplementary" / "data" / "decisive_parity_v2" / "parity_decisive_dense.json",
    "dose": ROOT / "supplementary" / "data" / "parity_dose_response" / "dose_response_merged.json",
}
EVENT_FIELDS = ("event", "onset", "max_step")


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def vector_key(counts: Iterable[int]) -> tuple[int, ...]:
    return tuple(int(v) for v in counts)


def vector_hash(counts: Iterable[int]) -> str:
    raw = ",".join(str(int(v)) for v in counts).encode("ascii")
    return hashlib.sha256(raw).hexdigest()[:16]


def records_by_vector(data: dict[str, Any]) -> dict[tuple[int, ...], dict[str, Any]]:
    comp_by_cid = {int(c["cid"]): c for c in data["compositions"]}
    grouped: dict[tuple[int, ...], dict[str, Any]] = {}
    for comp in data["compositions"]:
        key = vector_key(comp["counts"])
        if key in grouped:
            raise ValueError(f"duplicate count vector inside one input: {key}")
        grouped[key] = {
            "counts": key,
            "conditioning": float(comp["conditioning"]),
            "coverage": float(comp["coverage"]),
            "cid": int(comp["cid"]),
            "runs": [],
        }
    for row in data["records"]:
        comp = comp_by_cid[int(row["cid"])]
        grouped[vector_key(comp["counts"])]["runs"].append(dict(row))
    for cell in grouped.values():
        cell["runs"].sort(key=lambda r: int(r.get("seed", -1)))
    return grouped


def record_signature(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(row.get(key) for key in EVENT_FIELDS)


def overlap_audit(datasets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    grouped = {name: records_by_vector(datasets[name]) for name in ("v1", "headline", "dense")}
    audits: list[dict[str, Any]] = []
    for left, right in (("v1", "headline"), ("v1", "dense"), ("headline", "dense")):
        common = set(grouped[left]) & set(grouped[right])
        vectors = []
        comparisons = 0
        exact_all = True
        mismatch_runs = []
        for key in sorted(common):
            lrun = {int(r["seed"]): r for r in grouped[left][key]["runs"]}
            rrun = {int(r["seed"]): r for r in grouped[right][key]["runs"]}
            shared_seeds = sorted(set(lrun) & set(rrun))
            for seed in shared_seeds:
                comparisons += 1
                same = record_signature(lrun[seed]) == record_signature(rrun[seed])
                exact_all &= same
                if not same:
                    mismatch_runs.append({
                        "count_vector_hash": vector_hash(key), "seed": seed,
                        "left": {k: lrun[seed].get(k) for k in EVENT_FIELDS},
                        "right": {k: rrun[seed].get(k) for k in EVENT_FIELDS},
                    })
            vectors.append({
                "count_vector_hash": vector_hash(key),
                "counts": list(key),
                "shared_seed_ids": shared_seeds,
                "event_onset_max_step_exact_for_all_shared_seeds": all(
                    record_signature(lrun[s]) == record_signature(rrun[s]) for s in shared_seeds
                ),
            })
        audits.append({
            "left": left,
            "right": right,
            "overlapping_count_vectors": len(common),
            "same_seed_pairs_compared": comparisons,
            "same_seed_event_onset_max_step_exact_for_all": exact_all,
            "mismatch_runs": mismatch_runs,
            "vectors": vectors,
        })
    return {"comparisons": audits}


def rank_partial(x: Iterable[float], y: Iterable[float], z: Iterable[float]) -> float:
    """Partial Spearman via Pearson correlation of ranks residualized on z ranks."""
    x = np.asarray(list(x), dtype=float)
    y = np.asarray(list(y), dtype=float)
    z = np.asarray(list(z), dtype=float)
    if len(x) < 3 or len(y) != len(x) or len(z) != len(x):
        return float("nan")
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    design = np.column_stack((np.ones(len(rx)), rz))
    ex = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    ey = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    if np.std(ex) <= 1e-12 or np.std(ey) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def percentile_interval(values: list[float], point: float) -> dict[str, Any]:
    clean = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(clean) == 0:
        return {"estimate": float(point), "ci95": [None, None], "valid_replicates": 0}
    return {
        "estimate": float(point),
        "ci95": [float(np.quantile(clean, 0.025)), float(np.quantile(clean, 0.975))],
        "valid_replicates": int(len(clean)),
    }


def cluster_bootstrap_rows(
    cells: list[dict[str, Any]],
    value_fn,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    point = float(value_fn(cells))
    vals = []
    for _ in range(n_boot):
        picks = rng.integers(0, len(cells), size=len(cells))
        sample = [cells[int(i)] for i in picks]
        val = float(value_fn(sample))
        if np.isfinite(val):
            vals.append(val)
    return percentile_interval(vals, point)


def flatten_run_rows(cells: list[dict[str, Any]], outcome_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    conds, covs, outcomes = [], [], []
    for cell in cells:
        for row in cell["runs"]:
            conds.append(float(cell["conditioning"]))
            covs.append(float(cell["coverage"]))
            outcomes.append(float(row[outcome_key]))
    return np.asarray(conds), np.asarray(covs), np.asarray(outcomes)


def timing_rows(cells: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    conds, covs, onsets, events = [], [], [], []
    for cell in cells:
        for row in cell["runs"]:
            event = int(row["event"])
            conds.append(float(cell["conditioning"]))
            covs.append(float(cell["coverage"]))
            events.append(event)
            if event == 1 and row["onset"] is not None:
                onsets.append((float(cell["conditioning"]), float(row["onset"]), vector_hash(cell["counts"])))
    return np.asarray(conds), np.asarray(covs), np.asarray(events), np.asarray(onsets, dtype=object)


def timing_rho_run(cells: list[dict[str, Any]]) -> float:
    xs, ys = [], []
    for cell in cells:
        x = 1.0 / (float(cell["conditioning"]) + 0.01)
        for row in cell["runs"]:
            if int(row["event"]) == 1 and row["onset"] is not None:
                xs.append(x)
                ys.append(float(row["onset"]))
    if len(xs) < 3:
        return float("nan")
    return float(spearmanr(xs, ys).statistic)


def timing_rho_composition(cells: list[dict[str, Any]]) -> float:
    xs, ys = [], []
    for cell in cells:
        event_onsets = [float(r["onset"]) for r in cell["runs"] if int(r["event"]) == 1 and r["onset"] is not None]
        if event_onsets:
            xs.append(1.0 / (float(cell["conditioning"]) + 0.01))
            ys.append(float(np.median(event_onsets)))
    if len(xs) < 3:
        return float("nan")
    return float(spearmanr(xs, ys).statistic)


def permutation_timing(cells: list[dict[str, Any]], n_perm: int, rng: np.random.Generator) -> dict[str, Any]:
    active = [c for c in cells if any(int(r["event"]) == 1 and r["onset"] is not None for r in c["runs"])]
    x = np.asarray([1.0 / (float(c["conditioning"]) + 0.01) for c in active])
    y = np.asarray([float(np.median([r["onset"] for r in c["runs"] if int(r["event"]) == 1 and r["onset"] is not None])) for c in active])
    obs = float(spearmanr(x, y).statistic) if len(x) > 2 else float("nan")
    if not np.isfinite(obs):
        return {"method": "permute composition-level predictor labels among event-positive clusters", "p_one_sided": None}
    extreme = 0
    for _ in range(n_perm):
        rp = float(spearmanr(rng.permutation(x), y).statistic)
        extreme += rp >= obs - 1e-15
    return {
        "method": f"{n_perm:,} permutations of composition-level predictor labels among event-positive clusters",
        "null": "within the observed event-positive set, onset medians are exchangeable with respect to conditioning ranks",
        "p_one_sided": float((extreme + 1) / (n_perm + 1)),
        "permutations": int(n_perm),
    }


def composition_summaries(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for c in cells:
        rows = c["runs"]
        events = [int(r["event"]) for r in rows]
        observed = [float(r["onset"]) for r in rows if int(r["event"]) == 1 and r["onset"] is not None]
        out.append({
            "counts": c["counts"], "hash": vector_hash(c["counts"]),
            "conditioning": float(c["conditioning"]), "coverage": float(c["coverage"]),
            "n_runs": len(rows), "n_events": int(sum(events)), "event_rate": float(np.mean(events)),
            "median_event_onset": float(np.median(observed)) if observed else None,
            "n_event_onsets": len(observed),
        })
    return out


def affine_fit(x: Iterable[float], y: Iterable[float]) -> dict[str, Any]:
    x = np.asarray(list(x), dtype=float)
    y = np.asarray(list(y), dtype=float)
    if len(x) < 3 or len(y) != len(x):
        return {"n": int(len(x)), "intercept": None, "slope": None, "r_squared": None, "mae": None, "spearman_prediction_vs_observed": None, "kendall_prediction_vs_observed": None}
    design = np.column_stack((np.ones(len(x)), x))
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ beta
    ss_total = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / ss_total if ss_total > 0 else float("nan")
    return {
        "n": int(len(x)), "intercept": float(beta[0]), "slope": float(beta[1]),
        "r_squared": float(r2), "mae": float(np.mean(np.abs(y - pred))),
        "spearman_prediction_vs_observed": float(spearmanr(pred, y).statistic),
        "kendall_prediction_vs_observed": float(kendalltau(pred, y).statistic),
        "predictions": [float(v) for v in pred],
    }


def affine_validation(
    train_summaries: list[dict[str, Any]],
    test_summaries: list[dict[str, Any]],
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    train = [s for s in train_summaries if s["median_event_onset"] is not None]
    test = [s for s in test_summaries if s["median_event_onset"] is not None]
    tx = np.asarray([1.0 / (s["conditioning"] + 0.01) for s in train])
    ty = np.asarray([s["median_event_onset"] for s in train])
    vx = np.asarray([1.0 / (s["conditioning"] + 0.01) for s in test])
    vy = np.asarray([s["median_event_onset"] for s in test])
    train_fit = affine_fit(tx, ty)
    test_pred = float(train_fit["intercept"]) + float(train_fit["slope"]) * vx
    test_ss = float(np.sum((vy - np.mean(vy)) ** 2))
    test_oos = {
        "n": len(test),
        "intercept_frozen_from_headline": train_fit["intercept"],
        "slope_frozen_from_headline": train_fit["slope"],
        "r_squared_oos": float(1.0 - np.sum((vy - test_pred) ** 2) / test_ss) if test_ss > 0 else float("nan"),
        "mae_oos": float(np.mean(np.abs(vy - test_pred))),
        "spearman_frozen_prediction_vs_observed": float(spearmanr(test_pred, vy).statistic),
        "kendall_frozen_prediction_vs_observed": float(kendalltau(test_pred, vy).statistic),
    }
    test_fit = affine_fit(vx, vy)

    boot_train_slope, boot_train_r2 = [], []
    boot_oos_r2, boot_oos_mae, boot_oos_spear = [], [], []
    boot_oos_kendall = []
    boot_test_slope, boot_test_r2 = [], []
    for _ in range(n_boot):
        it = rng.integers(0, len(train), size=len(train))
        ib = rng.integers(0, len(test), size=len(test))
        btrain = affine_fit(tx[it], ty[it])
        if btrain["slope"] is None or btrain["r_squared"] is None:
            continue
        boot_train_slope.append(float(btrain["slope"]))
        boot_train_r2.append(float(btrain["r_squared"]))
        bx, by = vx[ib], vy[ib]
        pred = float(btrain["intercept"]) + float(btrain["slope"]) * bx
        ss = float(np.sum((by - np.mean(by)) ** 2))
        if ss > 0:
            boot_oos_r2.append(float(1.0 - np.sum((by - pred) ** 2) / ss))
        boot_oos_mae.append(float(np.mean(np.abs(by - pred))))
        boot_oos_spear.append(float(spearmanr(pred, by).statistic))
        boot_oos_kendall.append(float(kendalltau(pred, by).statistic))
        btest = affine_fit(vx[ib], vy[ib])
        if btest["slope"] is not None:
            boot_test_slope.append(float(btest["slope"]))
            boot_test_r2.append(float(btest["r_squared"]))

    return {
        "outcome": "composition median onset among event-positive compositions",
        "predictor": "x=1/(conditioning+0.01)",
        "headline_fit": {k: v for k, v in train_fit.items() if k != "predictions"},
        "headline_fit_cluster_bootstrap_ci95": {
            "slope": percentile_interval(boot_train_slope, float(train_fit["slope"]))["ci95"],
            "r_squared": percentile_interval(boot_train_r2, float(train_fit["r_squared"]))["ci95"],
        },
        "dense_novel_frozen_headline_test": test_oos,
        "dense_novel_oos_cluster_bootstrap_ci95": {
            "r_squared_oos": percentile_interval(boot_oos_r2, test_oos["r_squared_oos"])["ci95"],
            "mae_oos": percentile_interval(boot_oos_mae, test_oos["mae_oos"])["ci95"],
            "spearman_frozen_prediction_vs_observed": percentile_interval(boot_oos_spear, test_oos["spearman_frozen_prediction_vs_observed"])["ci95"],
            "kendall_frozen_prediction_vs_observed": percentile_interval(boot_oos_kendall, test_oos["kendall_frozen_prediction_vs_observed"])["ci95"],
        },
        "dense_novel_refit_diagnostic_not_prediction": {k: v for k, v in test_fit.items() if k != "predictions"},
        "dense_novel_refit_cluster_bootstrap_ci95": {
            "slope": percentile_interval(boot_test_slope, float(test_fit["slope"]))["ci95"],
            "r_squared": percentile_interval(boot_test_r2, float(test_fit["r_squared"]))["ci95"],
        },
        "bootstrap_method": "2,000 bootstrap samples of event-positive count-vector compositions; the frozen-headline validation bootstrap resamples training and novel-test composition clusters independently",
    }


def analyze_partial_and_timing(
    name: str,
    cells: list[dict[str, Any]],
    n_boot: int,
    n_perm: int,
    seed: int,
    budget: float,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    summaries = composition_summaries(cells)
    n_runs = sum(len(c["runs"]) for c in cells)
    n_events = sum(int(r["event"]) for c in cells for r in c["runs"])

    cond, cov, event, pseudo_time = [], [], [], []
    for c in cells:
        for r in c["runs"]:
            cond.append(float(c["conditioning"]))
            cov.append(float(c["coverage"]))
            e = int(r["event"])
            event.append(float(e))
            pseudo_time.append(float(r["onset"]) if e and r["onset"] is not None else float(r["max_step"]))
    cond = np.asarray(cond); cov = np.asarray(cov); event = np.asarray(event); pseudo_time = np.asarray(pseudo_time)

    run_partials = {}
    for value_name, y in (("budget_coded_onset", pseudo_time), ("binary_event", event)):
        for axis, x, z in (("conditioning_given_coverage", cond, cov), ("coverage_given_conditioning", cov, cond)):
            point = rank_partial(x, y, z)
            vals = []
            for _ in range(n_boot):
                picks = rng.integers(0, len(cells), size=len(cells))
                ys, xs, zs = [], [], []
                for p in picks:
                    c = cells[int(p)]
                    for r in c["runs"]:
                        e = int(r["event"])
                        ys.append(float(r["onset"]) if value_name == "budget_coded_onset" and e and r["onset"] is not None else (float(r["max_step"]) if value_name == "budget_coded_onset" else float(e)))
                        if axis == "conditioning_given_coverage":
                            xs.append(float(c["conditioning"])); zs.append(float(c["coverage"]))
                        else:
                            xs.append(float(c["coverage"])); zs.append(float(c["conditioning"]))
                v = rank_partial(xs, ys, zs)
                if np.isfinite(v): vals.append(v)
            run_partials[axis + "__" + value_name] = percentile_interval(vals, point)

    # Composition-level estimands: event probability and median onset among events.
    event_rate = np.asarray([s["event_rate"] for s in summaries])
    ccond = np.asarray([s["conditioning"] for s in summaries])
    ccov = np.asarray([s["coverage"] for s in summaries])
    comp_partial = {
        "conditioning_given_coverage_on_event_rate": rank_partial(ccond, event_rate, ccov),
        "coverage_given_conditioning_on_event_rate": rank_partial(ccov, event_rate, ccond),
    }
    for key, x, z in (
        ("conditioning_given_coverage_on_event_rate", ccond, ccov),
        ("coverage_given_conditioning_on_event_rate", ccov, ccond),
    ):
        values = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(summaries), size=len(summaries))
            values.append(rank_partial(x[pick], event_rate[pick], z[pick]))
        comp_partial[key] = percentile_interval(values, comp_partial[key])

    run_rho = timing_rho_run(cells)
    run_boot = cluster_bootstrap_rows(cells, timing_rho_run, n_boot, rng)
    comp_active = [s for s in summaries if s["median_event_onset"] is not None]
    comp_rho = timing_rho_composition(cells)
    comp_vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(comp_active), size=len(comp_active))
        sample = []
        for i in pick:
            s = comp_active[int(i)]
            sample.append({
                "counts": tuple(s["counts"]), "conditioning": s["conditioning"],
                "coverage": s["coverage"],
                "runs": [{"event": 1, "onset": s["median_event_onset"]}],
            })
        comp_vals.append(timing_rho_composition(sample))

    # Run-weighted Spearman point and nominal run-level p are retained for traceability;
    # the cluster bootstrap and composition permutation are the inferential summaries.
    event_x, event_y = [], []
    for c in cells:
        for r in c["runs"]:
            if int(r["event"]) == 1 and r["onset"] is not None:
                event_x.append(1.0 / (float(c["conditioning"]) + 0.01))
                event_y.append(float(r["onset"]))
    nominal = spearmanr(event_x, event_y) if len(event_x) > 2 else None
    rmst_assoc = composition_rmst_association(cells, budget, n_boot, seed + 101)
    return {
        "dataset": name,
        "composition_count": len(cells),
        "run_count": int(n_runs),
        "event_count": int(n_events),
        "censored_count": int(n_runs - n_events),
        "composition_clusters_with_events": int(sum(s["n_events"] > 0 for s in summaries)),
        "composition_clusters_with_no_events": int(sum(s["n_events"] == 0 for s in summaries)),
        "censoring_for_budget_coded_onset_partial": "right-censored runs assigned their observed training budget; interpret as a sensitivity proxy, not exact onset",
        "run_weighted_partial_spearman": run_partials,
        "composition_level_partial_spearman_event_rate": comp_partial,
        "composition_level_rmst_association_all_clusters": rmst_assoc,
        "timing_law": {
            "estimand": "among observed grokking events only; x=1/(conditioning+0.01), onset in steps",
            "run_weighted_rho": float(run_rho),
            "run_weighted_nominal_run_p": float(nominal.pvalue) if nominal is not None else None,
            "run_weighted_composition_cluster_bootstrap_ci95": run_boot["ci95"],
            "run_weighted_bootstrap_valid_replicates": run_boot["valid_replicates"],
            "composition_level_n": len(comp_active),
            "composition_level_rho_on_median_event_onset": float(comp_rho),
            "composition_level_cluster_bootstrap_ci95": percentile_interval(comp_vals, comp_rho)["ci95"],
            "composition_level_bootstrap_valid_replicates": percentile_interval(comp_vals, comp_rho)["valid_replicates"],
            "composition_level_predictor_permutation": permutation_timing(cells, n_perm, rng),
        },
        "composition_summaries": summaries,
    }


def enumerate_pairs(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    edges = []
    for i, left in enumerate(nodes):
        for right in nodes[i + 1:]:
            coverage_gap = abs(float(left["coverage"]) - float(right["coverage"]))
            cond_ratio = max(float(left["conditioning"]), float(right["conditioning"])) / min(float(left["conditioning"]), float(right["conditioning"]))
            if coverage_gap < 0.02 and cond_ratio > 2.0:
                if float(left["conditioning"]) > float(right["conditioning"]):
                    hi, lo = left, right
                else:
                    hi, lo = right, left
                delta = float(hi["event_rate"]) - float(lo["event_rate"])
                edges.append({
                    "higher_vector_hash": hi["hash"], "lower_vector_hash": lo["hash"],
                    "higher_counts": list(hi["counts"]), "lower_counts": list(lo["counts"]),
                    "higher_sources": hi["sources"], "lower_sources": lo["sources"],
                    "conditioning_ratio": float(hi["conditioning"]) / float(lo["conditioning"]),
                    "coverage_gap": coverage_gap,
                    "higher_event_rate": float(hi["event_rate"]),
                    "lower_event_rate": float(lo["event_rate"]),
                    "event_rate_gap": delta,
                    "direction": "win" if delta > 1e-12 else "loss" if delta < -1e-12 else "tie",
                    "sign": int(np.sign(delta)),
                })
    return edges


def pair_summary(edges: list[dict[str, Any]]) -> dict[str, Any]:
    ties = sum(e["direction"] == "tie" for e in edges)
    wins = sum(e["direction"] == "win" for e in edges)
    losses = sum(e["direction"] == "loss" for e in edges)
    gaps = np.asarray([float(e["event_rate_gap"]) for e in edges], dtype=float)
    signs = np.asarray([int(e["sign"]) for e in edges], dtype=float)
    non_tied = gaps[np.abs(gaps) > 1e-12]
    return {
        "eligible_pairs": len(edges), "tied_pairs": int(ties),
        "non_tied_pairs": int(wins + losses), "wins": int(wins), "losses": int(losses),
        "mean_event_rate_gap_all_pairs_ties_as_zero": float(np.mean(gaps)) if len(gaps) else None,
        "mean_event_rate_gap_non_tied": float(np.mean(non_tied)) if len(non_tied) else None,
        "graph_sign_score_sum_sign_over_all_pairs": float(np.mean(signs)) if len(signs) else None,
        "max_coverage_gap": float(max((e["coverage_gap"] for e in edges), default=float("nan"))),
        "mean_coverage_gap": float(np.mean([e["coverage_gap"] for e in edges])) if edges else None,
    }


def pair_node_permutation(
    nodes: list[dict[str, Any]], edges: list[dict[str, Any]], n_perm: int,
    n_boot: int, rng: np.random.Generator,
) -> dict[str, Any]:
    index = {n["hash"]: i for i, n in enumerate(nodes)}
    edge_idx = [(index[e["higher_vector_hash"]], index[e["lower_vector_hash"]]) for e in edges]
    profiles = [np.asarray(n["events"], dtype=float) for n in nodes]
    rates = np.asarray([float(np.mean(p)) for p in profiles])

    def stats_for(y: np.ndarray) -> tuple[float, float]:
        delta = np.asarray([y[h] - y[l] for h, l in edge_idx], dtype=float)
        return float(np.mean(np.sign(delta))), float(np.mean(delta))

    obs_sign, obs_gap = stats_for(rates)
    length_groups: dict[int, list[int]] = defaultdict(list)
    for i, p in enumerate(profiles):
        length_groups[len(p)].append(i)
    perm_sign = np.empty(n_perm, dtype=float)
    perm_gap = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        assigned = rates.copy()
        for ids in length_groups.values():
            chosen = rng.permutation(ids)
            assigned[np.asarray(ids, dtype=int)] = rates[np.asarray(chosen, dtype=int)]
        perm_sign[b], perm_gap[b] = stats_for(assigned)

    # Composition-node bootstrap with the observed matching graph; node weights
    # multiply all incident edges together, preserving shared-node dependence.
    boot_sign, boot_gap = [], []
    n_nodes = len(nodes)
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n_nodes, size=n_nodes), minlength=n_nodes)
        denom = 0
        ssum = 0.0
        gsum = 0.0
        for (hi, lo) in edge_idx:
            mult = int(w[hi] * w[lo])
            if mult:
                denom += mult
                delta = rates[hi] - rates[lo]
                ssum += mult * float(np.sign(delta))
                gsum += mult * float(delta)
        if denom:
            boot_sign.append(ssum / denom)
            boot_gap.append(gsum / denom)

    return {
        "permutation": {
            "method": f"{n_perm:,} whole outcome-profile permutations across count-vector nodes within equal profile-size strata; recompute every edge from the assigned node profile",
            "null": "complete seed outcome profiles are exchangeable across count-vector compositions, conditional on profile size and the fixed coverage/conditioning-selected graph; this is an unconditional node-exchangeability null, not a causal null conditional on exact coverage",
            "graph_dependency": "all incident pair outcomes share the same permuted node profile in each draw; pair signs are never permuted independently",
            "sign_score_observed": obs_sign,
            "sign_score_null_mean": float(np.mean(perm_sign)),
            "sign_score_p_one_sided": float((1 + np.sum(perm_sign >= obs_sign - 1e-15)) / (n_perm + 1)),
            "sign_score_p_two_sided": float((1 + np.sum(np.abs(perm_sign) >= abs(obs_sign) - 1e-15)) / (n_perm + 1)),
            "mean_gap_observed": obs_gap,
            "mean_gap_p_one_sided": float((1 + np.sum(perm_gap >= obs_gap - 1e-15)) / (n_perm + 1)),
            "permutations": int(n_perm),
        },
        "composition_node_bootstrap": {
            "method": "2,000 multinomial resamples of whole count-vector nodes; edge multiplicity is the product of its two endpoint bootstrap weights",
            "graph_dependency": "shared endpoint weights induce the same dependence graph in every bootstrap draw",
            "sign_score_ci95": percentile_interval(boot_sign, obs_sign)["ci95"],
            "mean_event_rate_gap_ci95": percentile_interval(boot_gap, obs_gap)["ci95"],
            "valid_replicates": len(boot_gap),
        },
    }


def coverage_adjusted_node_partial(nodes: list[dict[str, Any]], n_perm: int, n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    cond = np.asarray([n["conditioning"] for n in nodes], dtype=float)
    cov = np.asarray([n["coverage"] for n in nodes], dtype=float)
    rate = np.asarray([n["event_rate"] for n in nodes], dtype=float)
    rho = rank_partial(cond, rate, cov)
    boot = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(nodes), size=len(nodes))
        boot.append(rank_partial(cond[pick], rate[pick], cov[pick]))

    # Freedman-Lane residual permutation on the composition-level rank outcome.
    y = rankdata(rate)
    z = rankdata(cov)
    x = rankdata(cond)
    rz = np.column_stack((np.ones(len(z)), z))
    fit = rz @ np.linalg.lstsq(rz, y, rcond=None)[0]
    resid = y - fit
    xres = x - rz @ np.linalg.lstsq(rz, x, rcond=None)[0]

    def stat_y(yv: np.ndarray) -> float:
        yr = rankdata(yv)
        yres = yr - rz @ np.linalg.lstsq(rz, yr, rcond=None)[0]
        if np.std(yres) <= 1e-12 or np.std(xres) <= 1e-12:
            return float("nan")
        return float(np.corrcoef(xres, yres)[0, 1])

    obs = stat_y(y)
    extreme = 0
    for _ in range(n_perm):
        stat = stat_y(fit + rng.permutation(resid))
        extreme += np.isfinite(stat) and stat >= obs - 1e-15
    return {
        "composition_count": len(nodes),
        "partial_spearman_event_rate_conditioning_given_coverage": percentile_interval(boot, rho),
        "permutation": {
            "method": f"Freedman-Lane residual permutation on ranked composition event rates; whole count-vector node is the unit ({n_perm:,} draws)",
            "null": "ranked event rates have no additional linear rank association with conditioning after a rank-linear coverage term; residuals are exchangeable across count-vector nodes",
            "observed_statistic": obs,
            "p_one_sided_positive": float((extreme + 1) / (n_perm + 1)),
            "permutations": int(n_perm),
        },
    }


def make_pair_datasets(headline: dict[str, Any], dense: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    datasets = {"headline": headline, "dense": dense}
    by_source = {name: records_by_vector(d) for name, d in datasets.items()}
    raw_nodes = []
    for source in ("headline", "dense"):
        for key, cell in by_source[source].items():
            events = [int(r["event"]) for r in cell["runs"]]
            raw_nodes.append({
                "counts": key, "hash": vector_hash(key), "conditioning": cell["conditioning"],
                "coverage": cell["coverage"], "event_rate": float(np.mean(events)),
                "events": events, "sources": [source], "source_cids": {source: cell["cid"]},
            })

    pooled: dict[tuple[int, ...], dict[str, Any]] = {}
    duplicate_detail = {"exact_duplicate_seed_rows_removed": 0, "conflicting_duplicate_seed_rows_retained": 0, "conflicts": []}
    for source in ("headline", "dense"):
        for key, cell in by_source[source].items():
            node = pooled.setdefault(key, {
                "counts": key, "hash": vector_hash(key), "conditioning": cell["conditioning"],
                "coverage": cell["coverage"], "sources": [], "source_cids": {}, "seed_records": defaultdict(list),
            })
            if abs(node["conditioning"] - cell["conditioning"]) > 1e-10 or abs(node["coverage"] - cell["coverage"]) > 1e-10:
                raise ValueError("same count vector has inconsistent derived predictors")
            node["sources"].append(source)
            node["source_cids"][source] = cell["cid"]
            for row in cell["runs"]:
                seed = int(row["seed"])
                existing = node["seed_records"][seed]
                if existing:
                    if all(record_signature(prior["row"]) == record_signature(row) for prior in existing):
                        duplicate_detail["exact_duplicate_seed_rows_removed"] += 1
                        continue
                    duplicate_detail["conflicting_duplicate_seed_rows_retained"] += 1
                    duplicate_detail["conflicts"].append({
                        "count_vector_hash": vector_hash(key), "seed": seed,
                        "existing_sources": [prior["source"] for prior in existing], "new_source": source,
                        "existing_outcomes": [{k: prior["row"].get(k) for k in EVENT_FIELDS} for prior in existing],
                        "new_outcome": {k: row.get(k) for k in EVENT_FIELDS},
                    })
                existing.append({"source": source, "row": dict(row)})

    nodes = []
    for key in sorted(pooled):
        raw = pooled[key]
        events = []
        for seed in sorted(raw["seed_records"]):
            for item in raw["seed_records"][seed]:
                events.append(int(item["row"]["event"]))
        node = {k: v for k, v in raw.items() if k != "seed_records"}
        node["events"] = events
        node["event_rate"] = float(np.mean(events))
        node["sources"] = sorted(set(node["sources"]))
        nodes.append(node)
    return raw_nodes, nodes, duplicate_detail


def analyze_pairs(headline: dict[str, Any], dense: dict[str, Any], n_perm: int, n_boot: int, seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    raw_nodes, nodes, dedup = make_pair_datasets(headline, dense)
    raw_edges = enumerate_pairs(raw_nodes)
    edges = enumerate_pairs(nodes)
    for n in nodes:
        n["count_vector_hash"] = n["hash"]
        n["n_unique_seed_profiles"] = len(n["events"])
        n["n_events"] = int(sum(n["events"]))
    coverage_corr = float(spearmanr([n["conditioning"] for n in nodes], [n["coverage"] for n in nodes]).statistic)
    results = {
        "algorithm_reconstruction": {
            "source": "supplementary_material/supplementary/technical_appendix/appendix.tex, Pre-Specified Enumeration of All Matched Pairs",
            "thresholds": {"absolute_coverage_difference_strictly_less_than": 0.02, "conditioning_ratio_strictly_greater_than": 2.0},
            "outcome": "per-composition grok event rate across its observed seed runs; orient each edge from lower to higher conditioning; tied if rates are exactly equal",
        },
        "published_enumeration_reproduction": {
            "composition_rows": len(raw_nodes),
            "pair_counts": pair_summary(raw_edges),
            "historical_reported_values": {"eligible": 45, "tied": 7, "non_tied": 38, "wins": 36, "losses": 2, "one_sided_independent_sign_test_p": 2.7e-9},
            "pair_edges": raw_edges,
        },
        "count_vector_deduplicated_analysis": {
            "unique_count_vector_clusters": len(nodes),
            "sources": "headline 43 + dense 75, after exact count-vector collapse; 11 vectors occur in both sources",
            "seed_record_deduplication": dedup,
            "pair_counts": pair_summary(edges),
            "conditioning_coverage_spearman_across_unique_nodes": coverage_corr,
            "coverage_confounding_note": "The <0.02 pair caliper makes pairs close on the entropy coverage measure, but not exactly equal; conditioning and coverage remain associated across compositions. The graph permutation null below is unconditional over nodes and cannot by itself establish a coverage-conditional causal effect.",
            "node_permutation_and_bootstrap": pair_node_permutation(nodes, edges, n_perm, n_boot, rng),
            "coverage_adjusted_node_sensitivity": coverage_adjusted_node_partial(nodes, n_perm, n_boot, rng),
            "nodes": [{
                "count_vector_hash": n["hash"], "counts": list(n["counts"]),
                "conditioning": n["conditioning"], "coverage": n["coverage"],
                "sources": n["sources"], "n_seed_profiles_after_exact_dedup": len(n["events"]),
                "events": n["events"], "event_rate": n["event_rate"],
            } for n in nodes],
            "pair_edges": edges,
        },
    }
    rows = []
    for label, edge_list in (("published_118_rows", raw_edges), ("deduplicated_107_count_vectors", edges)):
        for edge in edge_list:
            rows.append({"analysis": label, **edge})
    return results, rows


def rmst(durations: Iterable[float], events: Iterable[int], tau: float) -> float:
    durations = np.asarray(list(durations), dtype=float)
    events = np.asarray(list(events), dtype=int)
    if len(durations) != len(events) or not len(durations):
        return float("nan")
    at_risk = len(durations)
    survival = 1.0
    previous = 0.0
    area = 0.0
    for t in sorted(set(float(v) for v in durations if float(v) <= tau)):
        area += survival * (t - previous)
        d = int(np.sum((durations == t) & (events == 1)))
        c = int(np.sum((durations == t) & (events == 0)))
        if at_risk:
            survival *= 1.0 - d / at_risk
        at_risk -= d + c
        previous = t
    if previous < tau:
        area += survival * (tau - previous)
    return float(area)


def composition_rmst_association(
    cells: list[dict[str, Any]], tau: float, n_boot: int, seed: int,
) -> dict[str, Any]:
    """Composition-level RMST associations; right-censored runs stay censored."""
    rng = np.random.default_rng(seed)

    def cell_rmst(cell: dict[str, Any]) -> float:
        ev = [int(r["event"]) for r in cell["runs"]]
        durations = [
            float(r["onset"]) if int(r["event"]) == 1 and r.get("onset") is not None else float(r["max_step"])
            for r in cell["runs"]
        ]
        return rmst(durations, ev, tau)

    cond = np.asarray([c["conditioning"] for c in cells], dtype=float)
    cov = np.asarray([c["coverage"] for c in cells], dtype=float)
    values = np.asarray([cell_rmst(c) for c in cells], dtype=float)
    points = {
        "conditioning_vs_rmst_spearman": float(spearmanr(cond, values).statistic),
        "coverage_vs_rmst_spearman": float(spearmanr(cov, values).statistic),
        "conditioning_vs_rmst_partial_given_coverage": rank_partial(cond, values, cov),
        "coverage_vs_rmst_partial_given_conditioning": rank_partial(cov, values, cond),
    }
    boot: dict[str, list[float]] = {key: [] for key in points}
    for _ in range(n_boot):
        pick = rng.integers(0, len(cells), size=len(cells))
        bc, bv, by = [], [], []
        for i in pick:
            cell = cells[int(i)]
            bc.append(float(cell["conditioning"]))
            bv.append(float(cell["coverage"]))
            by.append(cell_rmst(cell))
        boot["conditioning_vs_rmst_spearman"].append(float(spearmanr(bc, by).statistic))
        boot["coverage_vs_rmst_spearman"].append(float(spearmanr(bv, by).statistic))
        boot["conditioning_vs_rmst_partial_given_coverage"].append(rank_partial(bc, by, bv))
        boot["coverage_vs_rmst_partial_given_conditioning"].append(rank_partial(bv, by, bc))
    return {
        "tau_steps": float(tau),
        "n_composition_clusters": len(cells),
        "censoring": "all runs enter Kaplan-Meier RMST; event=0 records retain their right-censor max_step",
        "bootstrap": "resample whole count-vector composition clusters, retaining all seed records within each selected cluster",
        "associations": {key: percentile_interval(boot[key], points[key]) for key in points},
    }


def dose_cell_metrics(rows: list[dict[str, Any]], tau: float) -> tuple[float, float]:
    ev = [int(r["event"]) for r in rows]
    dur = [float(r["onset"]) if int(r["event"]) == 1 and r.get("onset") is not None else float(r["max_step"]) for r in rows]
    return float(np.mean(ev)), rmst(dur, ev, tau)


def dose_data(d: dict[str, Any]) -> list[dict[str, Any]]:
    by_dose: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in d["records"]:
        by_dose[int(row["dose"])].append(dict(row))
    out = []
    for dose in d["doses"]:
        did = int(dose["dose"])
        rows = by_dose[did]
        by_init: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_init[int(r["init_seed"])].append(r)
        out.append({
            "dose": did, "alpha": float(dose["alpha"]), "counts": vector_key(dose["counts"]),
            "conditioning": float(dose["conditioning"]), "coverage": float(dose["coverage"]),
            "rows": rows, "by_init": by_init,
        })
    return out


def hierarchical_dose_bootstrap(
    doses: list[dict[str, Any]], tau: float, n_boot: int, rng: np.random.Generator,
) -> dict[str, Any]:
    cond = np.asarray([d["conditioning"] for d in doses], dtype=float)
    rates, rmsts = [], []
    for b in range(n_boot):
        init_ids = sorted(set.intersection(*(set(d["by_init"]) for d in doses)))
        selected_init = rng.choice(init_ids, size=len(init_ids), replace=True)
        selected_dose = rng.integers(0, len(doses), size=len(doses))
        br, bt = [], []
        for di in selected_dose:
            d = doses[int(di)]
            rows = []
            for iid in selected_init:
                rows.extend(d["by_init"][int(iid)])
            r, t = dose_cell_metrics(rows, tau)
            br.append(r); bt.append(t)
        rates.append(float(spearmanr(cond[selected_dose], br).statistic))
        rmsts.append(float(spearmanr(cond[selected_dose], bt).statistic))
    rate_summary = percentile_interval(rates, float("nan"))
    rmst_summary = percentile_interval(rmsts, float("nan"))
    return {
        "event_rate_rho_ci95": rate_summary["ci95"], "rmst_rho_ci95": rmst_summary["ci95"],
        "valid_replicates_event_rate": rate_summary["valid_replicates"],
        "valid_replicates_rmst": rmst_summary["valid_replicates"],
        "requested_replicates": int(n_boot),
        "method": "hierarchical bootstrap: resample 16 dose/count-vector rungs and resample the same 8 init-seed IDs across all rungs; retain each init seed's two subset-seed records together; omit constant-rank draws where Spearman is undefined",
    }


def dose_permutation(doses: list[dict[str, Any]], tau: float, n_perm: int, rng: np.random.Generator) -> dict[str, Any]:
    cond = np.asarray([d["conditioning"] for d in doses], dtype=float)
    rates, times = [], []
    for d in doses:
        r, t = dose_cell_metrics(d["rows"], tau)
        rates.append(r); times.append(t)
    rates = np.asarray(rates); times = np.asarray(times)
    rho_rate = float(spearmanr(cond, rates).statistic)
    rho_rmst = float(spearmanr(cond, times).statistic)
    ex_rate = ex_rmst = 0
    for _ in range(n_perm):
        xp = rng.permutation(cond)
        ex_rate += float(spearmanr(xp, rates).statistic) >= rho_rate - 1e-15
        ex_rmst += float(spearmanr(xp, times).statistic) <= rho_rmst + 1e-15
    return {
        "method": "permute conditioning labels across the 16 whole dose/count-vector outcome blocks; never permute individual run rows or seed outcomes",
        "null": "the 16 dose-level outcome blocks are exchangeable with respect to conditioning labels; fixed ladder and within-rung seed/subset outcomes are retained",
        "conditioning_event_rate_spearman": rho_rate,
        "event_rate_p_one_sided_positive": float((ex_rate + 1) / (n_perm + 1)),
        "conditioning_rmst_spearman": rho_rmst,
        "rmst_p_one_sided_negative": float((ex_rmst + 1) / (n_perm + 1)),
        "permutations": int(n_perm),
    }


def analyze_dose(d: dict[str, Any], n_perm: int, n_boot: int, seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    doses = dose_data(d)
    rng = np.random.default_rng(seed)
    n_init = len(doses[0]["by_init"])
    n_subset_by_init = sorted({len(rows) for dose in doses for rows in dose["by_init"].values()})
    tau_values = [5000.0, 10000.0, float(d["steps"])]
    rows_out = []
    per_tau = {}
    for tau in tau_values:
        dose_rows = []
        for dose in doses:
            rate, t = dose_cell_metrics(dose["rows"], tau)
            boot_rate, boot_t = [], []
            init_ids = sorted(dose["by_init"])
            for _ in range(n_boot):
                selected = rng.choice(init_ids, size=len(init_ids), replace=True)
                sampled_rows = []
                for iid in selected:
                    sampled_rows.extend(dose["by_init"][int(iid)])
                r, rt = dose_cell_metrics(sampled_rows, tau)
                boot_rate.append(r); boot_t.append(rt)
            dose_rows.append({
                "dose": dose["dose"], "alpha": dose["alpha"], "conditioning": dose["conditioning"],
                "coverage": dose["coverage"], "n_count_vectors": 1, "n_runs": len(dose["rows"]),
                "n_init_clusters": len(init_ids), "subset_replicates_per_init": n_subset_by_init,
                "events": int(sum(int(r["event"]) for r in dose["rows"])),
                "event_rate": rate, "event_rate_ci95_init_cluster_bootstrap": percentile_interval(boot_rate, rate)["ci95"],
                "rmst": t, "rmst_ci95_init_cluster_bootstrap": percentile_interval(boot_t, t)["ci95"],
                "tau": tau,
            })
        trend_boot = hierarchical_dose_bootstrap(doses, tau, n_boot, rng)
        perm = dose_permutation(doses, tau, n_perm, rng)
        per_tau[str(int(tau))] = {
            "dose_level_summaries": dose_rows,
            "trend": {
                "conditioning_vs_event_rate_spearman": perm["conditioning_event_rate_spearman"],
                "conditioning_vs_event_rate_rho_ci95_hierarchical_bootstrap": trend_boot["event_rate_rho_ci95"],
                "event_rate_permutation_p_one_sided": perm["event_rate_p_one_sided_positive"],
                "conditioning_vs_rmst_spearman": perm["conditioning_rmst_spearman"],
                "conditioning_vs_rmst_rho_ci95_hierarchical_bootstrap": trend_boot["rmst_rho_ci95"],
                "rmst_permutation_p_one_sided": perm["rmst_p_one_sided_negative"],
            },
            "permutation": perm,
            "hierarchical_bootstrap": trend_boot,
        }
        for row in dose_rows:
            rows_out.append(row)
    total = len(d["records"])
    out = {
        "source": str(INPUTS["dose"].relative_to(ROOT)),
        "n_runs": total,
        "n_dose_count_vectors": len(doses),
        "n_subset_seed_levels_per_dose": len({int(r["subset_seed"]) for r in d["records"]}),
        "n_init_seed_levels": n_init,
        "hierarchy": {
            "dose": "16 fixed count-vector compositions; this is the treatment/composition layer",
            "subset_seed": "2 independent data realizations per dose that preserve the same support-pattern count vector; nested within dose",
            "init_seed": "8 initialization seeds crossed across all dose rungs; bootstrap/permutation retains seed clustering and repeated-seed pairing",
            "observations_per_dose": f"{len(doses[0]['rows'])} runs = {n_init} init clusters x {n_subset_by_init[0]} subset realizations per init",
            "independent_intervention_n": len(doses),
        },
        "censoring": "Censored records are retained at their right-censoring max_step. RMST is recomputed at tau=5,000, 10,000, and the full 15,000-step budget; runs with observed onset after a shorter tau contribute survival through tau.",
        "interval_note": "Per-dose intervals resample the 8 init-seed clusters and retain both subset records within each selected seed. The trend interval additionally resamples dose/count-vector rungs and draws the same init-seed IDs across rungs. These are conditional-on-the-observed-two-subset-draws intervals; no seed count is treated as a new dose composition.",
        "results_by_budget": per_tau,
    }
    return out, rows_out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        return
    names = fieldnames or list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def short_report(result: dict[str, Any], command: str) -> str:
    pairs = result["matched_pairs"]
    orig = pairs["published_enumeration_reproduction"]["pair_counts"]
    dedup = pairs["count_vector_deduplicated_analysis"]
    new = result["timing"]["dense_novel_64"]
    headline = result["timing"]["headline_43"]
    dose = result["dose"]
    headline_time = headline["timing_law"]
    novel_time = new["timing_law"]
    affine = result["affine_timing_validation"]
    dose15 = dose["results_by_budget"]["15000"]["trend"]
    dose05 = dose["results_by_budget"]["5000"]["trend"]
    dose10 = dose["results_by_budget"]["10000"]["trend"]
    cov_adjusted = dedup["coverage_adjusted_node_sensitivity"]
    pair_perm = dedup["node_permutation_and_bootstrap"]["permutation"]
    pair_boot = dedup["node_permutation_and_bootstrap"]["composition_node_bootstrap"]
    h_rmst = headline["composition_level_rmst_association_all_clusters"]["associations"]
    n_rmst = new["composition_level_rmst_association_all_clusters"]["associations"]
    overlap = result["input_audit"]["count_vector_overlap_audit"]["comparisons"]
    hd = next(x for x in overlap if x["left"] == "headline" and x["right"] == "dense")
    return f"""# Composition-Clustered Statistical Reanalysis

Command: `{command}`  
Environment: CPU-only reanalysis reading frozen JSON records (2 numeric threads; no training framework imported).

## Composition units and matched pairs

Matching rule (`|ΔC| < 0.02`, conditioning ratio `> 2`): row-level enumeration reproduces **{orig['eligible_pairs']} pairs ({orig['tied_pairs']} ties, {orig['wins']} wins / {orig['losses']} losses)**. The headline and dense banks share **{hd['overlapping_count_vectors']} identical count vectors** ({dedup['seed_record_deduplication']['exact_duplicate_seed_rows_removed']} duplicate seed rows removed). Deduplicating yields **{dedup['unique_count_vector_clusters']} unique composition nodes** and **{dedup['pair_counts']['eligible_pairs']} matched edges ({dedup['pair_counts']['tied_pairs']} ties, {dedup['pair_counts']['wins']} wins / {dedup['pair_counts']['losses']} losses)**.

One-sided node-profile permutation preserving shared-node graph dependencies yields `p = {pair_perm['sign_score_p_one_sided']:.4g}` (mean event-rate gap node-bootstrap 95% CI `{pair_boot['mean_event_rate_gap_ci95']}`). Across the 107 unique nodes, Spearman(`C`, `E`) = `{dedup['conditioning_coverage_spearman_across_unique_nodes']:+.3f}`, and coverage-adjusted node-level partial Spearman is `{cov_adjusted['partial_spearman_event_rate_conditioning_given_coverage']['estimate']:+.3f}` (95% CI `{cov_adjusted['partial_spearman_event_rate_conditioning_given_coverage']['ci95']}`, Freedman-Lane `p = {cov_adjusted['permutation']['p_one_sided_positive']:.4g}`).

## Timing law and unseen-composition transfer

Headline (**{headline['run_count']} runs / {headline['event_count']} events / {headline['composition_count']} clusters**): event-only run-weighted `Spearman(1/(E+0.01), onset) = {headline_time['run_weighted_rho']:+.3f}` (cluster-bootstrap 95% CI `{headline_time['run_weighted_composition_cluster_bootstrap_ci95']}`); composition-median Spearman = `{headline_time['composition_level_rho_on_median_event_onset']:+.3f}` (`n = {headline_time['composition_level_n']}`).

Excluding the **{hd['overlapping_count_vectors']}** shared count vectors from the {result['timing']['dense_full_75']['composition_count']}-composition dense bank leaves **{new['composition_count']} unseen compositions ({new['run_count']} runs, {new['event_count']} events)** with run-weighted `rho = {novel_time['run_weighted_rho']:+.3f}` (95% CI `{novel_time['run_weighted_composition_cluster_bootstrap_ci95']}`) and median-onset `rho = {novel_time['composition_level_rho_on_median_event_onset']:+.3f}` (`n = {novel_time['composition_level_n']}`).

Affine step-level fit `a + b/(E+0.01)` on the **{affine['headline_fit']['n']} headline event-positive medians**: `a = {affine['headline_fit']['intercept']:.1f}`, `b = {affine['headline_fit']['slope']:.2f}`, `R^2 = {affine['headline_fit']['r_squared']:.3f}`. Evaluated frozen on the **{affine['dense_novel_frozen_headline_test']['n']} unseen compositions**: OOS `R^2 = {affine['dense_novel_frozen_headline_test']['r_squared_oos']:.3f}`, MAE = `{affine['dense_novel_frozen_headline_test']['mae_oos']:.1f}`, rank Spearman = `{affine['dense_novel_frozen_headline_test']['spearman_frozen_prediction_vs_observed']:+.3f}`.

15k RMST partial Spearman (all compositions, right-censored runs retained): headline `E | C = {h_rmst['conditioning_vs_rmst_partial_given_coverage']['estimate']:+.3f}` (`{h_rmst['conditioning_vs_rmst_partial_given_coverage']['ci95']}`), `C | E = {h_rmst['coverage_vs_rmst_partial_given_conditioning']['estimate']:+.3f}` (`{h_rmst['coverage_vs_rmst_partial_given_conditioning']['ci95']}`); 64 unseen compositions `E | C = {n_rmst['conditioning_vs_rmst_partial_given_coverage']['estimate']:+.3f}` (`{n_rmst['conditioning_vs_rmst_partial_given_coverage']['ci95']}`), `C | E = {n_rmst['coverage_vs_rmst_partial_given_conditioning']['estimate']:+.3f}` (`{n_rmst['coverage_vs_rmst_partial_given_conditioning']['ci95']}`).

## 16-rung fixed-coverage dose ladder (256 runs)

16 count-vector dose rungs x 2 data draws x 8 shared initialization seeds. At 15k budget: conditioning vs. event-rate `rho = {dose15['conditioning_vs_event_rate_spearman']:+.3f}` (hierarchical bootstrap 95% CI `{dose15['conditioning_vs_event_rate_rho_ci95_hierarchical_bootstrap']}`, permutation `p = {dose15['event_rate_permutation_p_one_sided']:.4g}`); conditioning vs. RMST `rho = {dose15['conditioning_vs_rmst_spearman']:+.3f}` (95% CI `{dose15['conditioning_vs_rmst_rho_ci95_hierarchical_bootstrap']}`, `p = {dose15['rmst_permutation_p_one_sided']:.4g}`). Across horizons 5k / 10k / 15k: event-rate `rho = {dose05['conditioning_vs_event_rate_spearman']:+.3f} / {dose10['conditioning_vs_event_rate_spearman']:+.3f} / {dose15['conditioning_vs_event_rate_spearman']:+.3f}`; RMST `rho = {dose05['conditioning_vs_rmst_spearman']:+.3f} / {dose10['conditioning_vs_rmst_spearman']:+.3f} / {dose15['conditioning_vs_rmst_spearman']:+.3f}`.

## Reproduction

```bash
python rebuttal/analysis/cluster_stats.py --permutations 10000 --bootstrap 2000 --seed 20261025
```
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--pilot", action="store_true", help="quick pipeline check; writes separate *_pilot artifacts")
    parser.add_argument("--dose-only-refresh", action="store_true", help="recompute the dose section of an existing full result without rerunning timing/pair analyses")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if args.pilot:
        args.permutations = min(args.permutations, 200)
        args.bootstrap = min(args.bootstrap, 100)
    if args.dose_only_refresh:
        if args.pilot:
            parser.error("--dose-only-refresh cannot be combined with --pilot")
        out = args.out_dir.resolve()
        result_path = out / "cluster_stats.json"
        if not result_path.exists():
            parser.error(f"full result does not exist: {result_path}")
        start = time.time()
        result = read_json(result_path)
        dose_input = read_json(INPUTS["dose"])
        dose_result, dose_rows = analyze_dose(dose_input, args.permutations, args.bootstrap, args.seed + 55)
        result["dose"] = dose_result
        result["metadata"]["dose_only_refresh"] = {
            "bootstrap_replicates": args.bootstrap,
            "permutation_replicates": args.permutations,
            "elapsed_seconds": round(time.time() - start, 3),
            "note": "Deterministic refresh of the full-run dose section after correcting valid bootstrap draw counts; other sections retain their original full-run values.",
        }
        write_json(result_path, result)
        write_csv(out / "cluster_stats_dose.csv", dose_rows)
        command = f"python rebuttal/analysis/cluster_stats.py --permutations {args.permutations} --bootstrap {args.bootstrap} --seed {args.seed}"
        (out / "cluster_stats_report.md").write_text(short_report(result, command), encoding="utf-8", newline="\n")
        print(f"Refreshed {result_path}")
        print(f"Refreshed {out / 'cluster_stats_dose.csv'}")
        print(f"Refreshed {out / 'cluster_stats_report.md'}")
        print(f"elapsed_seconds={result['metadata']['dose_only_refresh']['elapsed_seconds']}")
        return 0
    start = time.time()

    datasets = {name: read_json(path) for name, path in INPUTS.items() if name != "dose"}
    dose_input = read_json(INPUTS["dose"])
    audit = overlap_audit(datasets)
    grouped = {name: records_by_vector(datasets[name]) for name in ("headline", "dense")}
    main_cells = list(grouped["headline"].values())
    dense_all = list(grouped["dense"].values())
    main_keys = set(grouped["headline"])
    dense_novel = [cell for key, cell in grouped["dense"].items() if key not in main_keys]

    timing = {
        "headline_43": analyze_partial_and_timing("headline-v2 43 compositions", main_cells, args.bootstrap, args.permutations, args.seed + 11, float(datasets["headline"]["steps"])),
        "dense_full_75": analyze_partial_and_timing("dense full 75 compositions; includes repeated count vectors", dense_all, args.bootstrap, args.permutations, args.seed + 22, float(datasets["dense"]["steps"])),
        "dense_novel_64": analyze_partial_and_timing("dense novel compositions after count-vector exclusion", dense_novel, args.bootstrap, args.permutations, args.seed + 33, float(datasets["dense"]["steps"])),
    }
    affine = affine_validation(
        timing["headline_43"]["composition_summaries"],
        timing["dense_novel_64"]["composition_summaries"],
        args.bootstrap,
        np.random.default_rng(args.seed + 66),
    )
    pair_result, pair_rows = analyze_pairs(datasets["headline"], datasets["dense"], args.permutations, args.bootstrap, args.seed + 44)
    dose_result, dose_rows = analyze_dose(dose_input, args.permutations, args.bootstrap, args.seed + 55)

    result = {
        "metadata": {
            "script": "rebuttal/analysis/cluster_stats.py",
            "generated_utc_date": "2026-10-25",
            "python_version": sys.version.split()[0],
            "cpu_only": True,
            "thread_caps": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "bootstrap_replicates": args.bootstrap,
            "permutation_replicates": args.permutations,
            "random_seed": args.seed,
            "pilot": bool(args.pilot),
            "elapsed_seconds": None,
        },
        "input_audit": {
            "files": {k: str(v.relative_to(ROOT)) for k, v in INPUTS.items()},
            "count_vector_overlap_audit": audit,
            "headline_count_vector_clusters": len(main_cells),
            "dense_full_count_vector_clusters": len(dense_all),
            "dense_new_count_vector_clusters_excluding_headline": len(dense_novel),
            "dense_new_runs_excluding_headline": sum(len(c["runs"]) for c in dense_novel),
            "v1_headline_dense_note": "v1 shares one uniform count vector with headline and dense; v1 is not pooled into A1 headline/dense estimates. Across any pooled analysis, the vector hash/counts define the cluster, not source cid.",
        },
        "timing": timing,
        "affine_timing_validation": affine,
        "matched_pairs": pair_result,
        "dose": dose_result,
    }
    result["metadata"]["elapsed_seconds"] = round(time.time() - start, 3)
    suffix = "_pilot" if args.pilot else ""
    stem = "cluster_stats" + suffix
    out = args.out_dir.resolve()
    write_json(out / f"{stem}.json", result)
    write_csv(out / f"{stem}_pairs.csv", pair_rows)
    write_csv(out / f"{stem}_dose.csv", dose_rows)
    timing_csv = []
    for key, summary in timing.items():
        tl = summary["timing_law"]
        timing_csv.append({
            "dataset": key, "composition_count": summary["composition_count"], "run_count": summary["run_count"],
            "event_count": summary["event_count"], "censored_count": summary["censored_count"],
            "event_positive_compositions": summary["composition_clusters_with_events"],
            "run_weighted_timing_rho": tl["run_weighted_rho"],
            "run_weighted_timing_ci95": json.dumps(tl["run_weighted_composition_cluster_bootstrap_ci95"]),
            "composition_level_n": tl["composition_level_n"],
            "composition_level_median_onset_rho": tl["composition_level_rho_on_median_event_onset"],
            "composition_level_timing_ci95": json.dumps(tl["composition_level_cluster_bootstrap_ci95"]),
            "partial_cond_given_cov_event_rate": summary["composition_level_partial_spearman_event_rate"]["conditioning_given_coverage_on_event_rate"]["estimate"],
            "partial_cond_given_cov_event_rate_ci95": json.dumps(summary["composition_level_partial_spearman_event_rate"]["conditioning_given_coverage_on_event_rate"]["ci95"]),
            "partial_cov_given_cond_event_rate": summary["composition_level_partial_spearman_event_rate"]["coverage_given_conditioning_on_event_rate"]["estimate"],
            "partial_cov_given_cond_event_rate_ci95": json.dumps(summary["composition_level_partial_spearman_event_rate"]["coverage_given_conditioning_on_event_rate"]["ci95"]),
            "partial_cond_given_cov_rmst": summary["composition_level_rmst_association_all_clusters"]["associations"]["conditioning_vs_rmst_partial_given_coverage"]["estimate"],
            "partial_cond_given_cov_rmst_ci95": json.dumps(summary["composition_level_rmst_association_all_clusters"]["associations"]["conditioning_vs_rmst_partial_given_coverage"]["ci95"]),
            "partial_cov_given_cond_rmst": summary["composition_level_rmst_association_all_clusters"]["associations"]["coverage_vs_rmst_partial_given_conditioning"]["estimate"],
            "partial_cov_given_cond_rmst_ci95": json.dumps(summary["composition_level_rmst_association_all_clusters"]["associations"]["coverage_vs_rmst_partial_given_conditioning"]["ci95"]),
        })
    write_csv(out / f"{stem}_timing.csv", timing_csv)
    command = f"python rebuttal/analysis/cluster_stats.py --permutations {args.permutations} --bootstrap {args.bootstrap} --seed {args.seed}" + (" --pilot" if args.pilot else "")
    (out / f"{stem}_report.md").write_text(short_report(result, command), encoding="utf-8", newline="\n")
    print(f"Wrote {out / f'{stem}.json'}")
    print(f"Wrote {out / f'{stem}_timing.csv'}")
    print(f"Wrote {out / f'{stem}_pairs.csv'}")
    print(f"Wrote {out / f'{stem}_dose.csv'}")
    print(f"Wrote {out / f'{stem}_report.md'}")
    print(f"elapsed_seconds={result['metadata']['elapsed_seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
