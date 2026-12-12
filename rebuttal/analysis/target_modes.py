"""Target-weighted Walsh spectral analysis for the frozen parity compositions.

This script reads the two frozen decisive-parity JSON files, the frozen NTK
trajectory artifacts, and the read-only E2 geometry manifest. It writes only
files named ``target_modes*`` under ``rebuttal/results``. No model is trained
and no GPU is used.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Keep the numerical libraries CPU-only and bounded even when the caller did
# not export thread limits before launching Python.
for _thread_env in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_thread_env] = "2"

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "main": ROOT / "results/decisive_parity_v2/parity_decisive_v2.json",
    "dense": ROOT / "results/decisive_parity_v2/parity_decisive_dense.json",
}
NTK_ANALYSIS = ROOT / "results/ntk_lazy_rich/analysis.json"
NTK_TRAJECTORIES = ROOT / "results/ntk_lazy_rich/trajectories.jsonl"
PARITY_TEASER_CURVES = ROOT / "results/parity_teaser/teaser_curves.json"
E2_MANIFEST = ROOT / "rebuttal/results/paired_design_geometry.json"
OUT_DIR = ROOT / "rebuttal/results"
JSON_OUT = OUT_DIR / "target_modes_results.json"
CSV_OUT = OUT_DIR / "target_modes_compositions.csv"
REPORT_OUT = OUT_DIR / "target_modes_report.md"

SEED = 20261025
BOOTSTRAP_REPLICATES = 2000
PERMUTATION_CHECKS_PER_MULTISET = 64
WEIGHT_DECAY = 0.01
EIG_RTOL = 1e-8
EIG_ATOL = 1e-10
RIDGE_IN_RECORDED_CONDITIONING = 1e-8


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def walsh_rows(n_support_bits: int) -> tuple[np.ndarray, list[int]]:
    """Rows are support patterns; columns are nonempty Walsh characters."""
    n_patterns = 1 << n_support_bits
    # Match src.parity_conditioning.support_characters: increasing subset size,
    # then lexicographic order within each size.
    masks = sorted(range(1, n_patterns), key=lambda mask: (mask.bit_count(), mask))
    rows = np.empty((n_patterns, len(masks)), dtype=np.float64)
    for pattern in range(n_patterns):
        for j, mask in enumerate(masks):
            rows[pattern, j] = -1.0 if (pattern & mask).bit_count() % 2 else 1.0
    return rows, masks


def gram_from_counts(counts: list[int] | np.ndarray, x: np.ndarray) -> np.ndarray:
    """Exact training Gram for columns divided by sqrt(7), then averaged by n."""
    p = np.asarray(counts, dtype=np.float64)
    p /= p.sum()
    g = (x.T * p) @ x / x.shape[1]
    return (g + g.T) * 0.5


def eigenspace_groups(
    eigvals: np.ndarray, eigvecs: np.ndarray, target_col: int
) -> list[dict[str, Any]]:
    """Group repeated/near-repeated eigenvalues and use projector target mass."""
    groups: list[list[int]] = []
    for i, val in enumerate(eigvals):
        if not groups:
            groups.append([i])
            continue
        prev = eigvals[groups[-1][-1]]
        tol = EIG_ATOL + EIG_RTOL * max(abs(float(val)), abs(float(prev)))
        if abs(float(val - prev)) <= tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    out: list[dict[str, Any]] = []
    for idxs in groups:
        # The squared norm of the projection onto the whole eigenspace is
        # invariant to the arbitrary basis returned for a repeated eigenvalue.
        mass = float(np.sum(eigvecs[target_col, idxs] ** 2))
        out.append(
            {
                "eigenvalue": float(np.mean(eigvals[idxs])),
                "eigenvalue_min": float(eigvals[idxs[0]]),
                "eigenvalue_max": float(eigvals[idxs[-1]]),
                "multiplicity": len(idxs),
                "target_mass": mass,
            }
        )
    # Remove accumulated floating-point drift from projection weights.
    total = sum(g["target_mass"] for g in out)
    if total > 0:
        for g in out:
            g["target_mass"] /= total
    return out


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(v[min(int(np.searchsorted(cdf, q, side="left")), len(v) - 1)])


def target_t95(groups: list[dict[str, Any]], weight_decay: float) -> float:
    """Time to 95% of target-coordinate plateau under the paper's modal ODE.

    This is a descriptive frozen-feature relaxation proxy, not a grokking-time
    prediction: it uses the actual fixed-feature modal formula but has no
    calibrated classification margin.
    """
    vals = np.asarray([g["eigenvalue"] for g in groups], dtype=np.float64)
    weights = np.asarray([g["target_mass"] for g in groups], dtype=np.float64)
    plateau_weights = weights * vals / (vals + weight_decay)
    plateau = float(np.sum(plateau_weights))
    if plateau <= 0:
        return 0.0

    def remaining(t: float) -> float:
        return float(np.sum(plateau_weights * np.exp(-(vals + weight_decay) * t)) / plateau)

    lo, hi = 0.0, 1.0
    while remaining(hi) > 0.05:
        hi *= 2.0
        if hi > 1e12:
            return float("inf")
    for _ in range(100):
        mid = (lo + hi) * 0.5
        if remaining(mid) > 0.05:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) * 0.5)


def calc_spectral(
    counts: list[int], x: np.ndarray, target_col: int, *, calculate_t95: bool = True
) -> dict[str, Any]:
    g = gram_from_counts(counts, x)
    eigvals, eigvecs = np.linalg.eigh(g)
    groups = eigenspace_groups(eigvals, eigvecs, target_col)
    min_group = groups[0]
    low2_groups: list[dict[str, Any]] = []
    low2_dim = 0
    for group in groups:
        if low2_dim >= 2:
            break
        low2_groups.append(group)
        low2_dim += group["multiplicity"]
    masses = np.asarray([q["target_mass"] for q in groups], dtype=np.float64)
    means = np.asarray([q["eigenvalue"] for q in groups], dtype=np.float64)
    target_inverse = float(np.sum(masses / means))
    target_inverse_wd = float(np.sum(masses / (means + WEIGHT_DECAY)))
    return {
        "gram": g,
        "eigenvalues_ascending": eigvals,
        "eigenspace_groups": groups,
        "lambda_min": float(eigvals[0]),
        "lambda_min_multiplicity": int(min_group["multiplicity"]),
        "target_min_mass": float(min_group["target_mass"]),
        "target_min_projection_norm": math.sqrt(max(0.0, float(min_group["target_mass"]))),
        "target_low2_mass": float(sum(q["target_mass"] for q in low2_groups)),
        "target_low2_dim_with_ties": int(low2_dim),
        "target_inverse_eigenvalue_moment": target_inverse,
        "target_modal_time_constant_wd_0_01": target_inverse_wd,
        "target_t95_modal_response_wd_0_01": (
            target_t95(groups, WEIGHT_DECAY) if calculate_t95 else None
        ),
        "target_weighted_mean_eigenvalue": float(np.sum(masses * means)),
        "target_weighted_q10_eigenvalue": weighted_quantile(means, masses, 0.10),
        "target_weighted_q50_eigenvalue": weighted_quantile(means, masses, 0.50),
        "target_weighted_q90_eigenvalue": weighted_quantile(means, masses, 0.90),
        "trace": float(np.trace(g)),
    }


def km_rmst(records: list[dict[str, Any]], tau: float) -> float:
    """Kaplan-Meier restricted mean through tau using event/censor times."""
    obs: list[tuple[float, int]] = []
    for r in records:
        if int(r["event"]) == 1 and r.get("onset") is not None:
            time = float(r["onset"])
            obs.append((min(time, tau), int(time <= tau)))
        else:
            time = float(r.get("max_step", tau))
            obs.append((min(time, tau), 0))
    times = sorted({t for t, _ in obs if t <= tau})
    survival = 1.0
    prev = 0.0
    area = 0.0
    for t in times:
        area += survival * max(0.0, t - prev)
        if t >= tau:
            prev = tau
            break
        at_risk = sum(1 for tt, _ in obs if tt >= t)
        events = sum(1 for tt, ee in obs if tt == t and ee == 1)
        if at_risk and events:
            survival *= 1.0 - events / at_risk
        prev = t
    if prev < tau:
        area += survival * (tau - prev)
    return float(area)


def load_dataset(name: str, path: Path, x: np.ndarray, target_col: int) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    recs_by_cid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in data["records"]:
        recs_by_cid[int(r["cid"])].append(r)
    rows: list[dict[str, Any]] = []
    counts_seen: set[tuple[int, ...]] = set()
    if tuple(data["support"]) != (0, 3, 7) or len(data["support"]) != 3:
        raise ValueError(f"Unexpected sparse parity support in {path}: {data['support']}")
    for comp in data["compositions"]:
        cid = int(comp["cid"])
        counts = [int(v) for v in comp["counts"]]
        key = tuple(counts)
        if len(counts) != 8 or sum(counts) != int(data["train_size"]):
            raise ValueError(f"Bad support-pattern counts in {path}, cid={cid}")
        if key in counts_seen:
            raise ValueError(f"Duplicate count vector inside {name}: cid={cid}")
        counts_seen.add(key)
        spectral = calc_spectral(counts, x, target_col)
        records = recs_by_cid.get(cid, [])
        if len(records) == 0:
            raise ValueError(f"No seed records for {name} cid={cid}")
        events = [r for r in records if int(r["event"]) == 1 and r.get("onset") is not None]
        p = np.asarray(counts, dtype=np.float64) / sum(counts)
        entropy = -float(np.sum(p[p > 0] * np.log(p[p > 0])))
        row: dict[str, Any] = {
            "dataset": name,
            "cid": cid,
            "composition_key": ",".join(map(str, counts)),
            "counts": counts,
            "minimum_count": int(min(counts)),
            "minimum_count_pattern_codes": [i for i, c in enumerate(counts) if c == min(counts)],
            "minimum_pattern_target_labels": [1 if i.bit_count() % 2 == 0 else -1 for i, c in enumerate(counts) if c == min(counts)],
            "n_seeds": len(records),
            "event_count": len(events),
            "event_rate": len(events) / len(records),
            "rmst_steps": km_rmst(records, float(data["steps"])),
            "event_conditional_mean_onset": float(np.mean([r["onset"] for r in events])) if events else None,
            "event_conditional_median_onset": float(np.median([r["onset"] for r in events])) if events else None,
            "coverage": float(math.exp(entropy) / len(counts)),
            "stored_conditioning": float(comp["conditioning"]),
            "stored_conditioning_minus_recomputed_plus_ridge": float(
                comp["conditioning"] - (spectral["lambda_min"] + RIDGE_IN_RECORDED_CONDITIONING)
            ),
            "full_rank": bool(comp.get("full_rank", False)),
            "eigenvalues_ascending": spectral["eigenvalues_ascending"].tolist(),
            "eigenspace_groups": spectral["eigenspace_groups"],
        }
        for k, v in spectral.items():
            if k not in {"gram", "eigenvalues_ascending", "eigenspace_groups"}:
                row[k] = v
        rows.append(row)
    return rows


def grouped_spearman(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(rx @ rx) * float(ry @ ry))
    return float((rx @ ry) / denom) if denom > 0 else float("nan")


def compare_predictors(
    rows: list[dict[str, Any]],
    outcome: str,
    rng: np.random.Generator,
    replicates: int,
) -> dict[str, Any]:
    valid = [r for r in rows if r.get(outcome) is not None and np.isfinite(float(r[outcome]))]
    x_lmin = np.asarray([float(r["lambda_min"]) for r in valid])
    x_targ = np.asarray([float(r["target_modal_time_constant_wd_0_01"]) for r in valid])
    y = np.asarray([float(r[outcome]) for r in valid])
    r_lmin = grouped_spearman(x_lmin, y)
    r_targ = grouped_spearman(x_targ, y)
    # Expected directions: larger lambda_min -> more events / less time;
    # larger target relaxation time -> fewer events / more time.
    if outcome == "event_rate":
        s_lmin, s_targ = 1.0, -1.0
    else:
        s_lmin, s_targ = -1.0, 1.0
    delta = s_targ * r_targ - s_lmin * r_lmin
    n = len(valid)
    l_bs = np.empty(replicates, dtype=np.float64)
    t_bs = np.empty(replicates, dtype=np.float64)
    d_bs = np.empty(replicates, dtype=np.float64)
    for b in range(replicates):
        ix = rng.integers(0, n, size=n)
        a = grouped_spearman(x_lmin[ix], y[ix])
        z = grouped_spearman(x_targ[ix], y[ix])
        l_bs[b] = a
        t_bs[b] = z
        d_bs[b] = s_targ * z - s_lmin * a

    def interval(values: np.ndarray) -> list[float | None]:
        valid_bs = values[np.isfinite(values)]
        if len(valid_bs) == 0:
            return [None, None]
        q = np.quantile(valid_bs, [0.025, 0.975]).tolist()
        return [float(q[0]), float(q[1])]

    return {
        "n_compositions": n,
        "lambda_min": {
            "spearman_rho": r_lmin,
            "direction_aligned_strength": float(s_lmin * r_lmin),
            "bootstrap_95_ci": interval(l_bs),
        },
        "target_modal_time_constant_wd_0_01": {
            "spearman_rho": r_targ,
            "direction_aligned_strength": float(s_targ * r_targ),
            "bootstrap_95_ci": interval(t_bs),
        },
        "target_minus_lambda_direction_aligned_rho": float(delta),
        "target_minus_lambda_bootstrap_95_ci": interval(d_bs),
        "bootstrap_replicates": replicates,
    }


def association_table(rows: list[dict[str, Any]], rng: np.random.Generator) -> dict[str, Any]:
    out: dict[str, Any] = {}
    predictors = [
        "lambda_min",
        "target_modal_time_constant_wd_0_01",
        "target_inverse_eigenvalue_moment",
        "target_min_mass",
        "target_low2_mass",
        "target_t95_modal_response_wd_0_01",
    ]
    outcomes = ["event_rate", "rmst_steps", "event_conditional_mean_onset"]
    for outcome in outcomes:
        filtered = [r for r in rows if r.get(outcome) is not None and np.isfinite(float(r[outcome]))]
        out[outcome] = {
            predictor: {
                "n_compositions": len(filtered),
                "spearman_rho": grouped_spearman(
                    np.asarray([float(r[predictor]) for r in filtered]),
                    np.asarray([float(r[outcome]) for r in filtered]),
                ),
            }
            for predictor in predictors
        }
        out[outcome]["primary_pair_comparison"] = compare_predictors(
            rows, outcome, rng, BOOTSTRAP_REPLICATES
        )
    return out


def validate_interlacing_and_trace(rows: list[dict[str, Any]]) -> dict[str, Any]:
    max_trace_error = 0.0
    max_interlacing_violation = 0.0
    n_violations = 0
    for row in rows:
        p = np.asarray(row["counts"], dtype=np.float64)
        p /= p.sum()
        full_desc = np.sort(p)[::-1]
        eig_desc = np.asarray(row["eigenvalues_ascending"])[::-1]
        max_trace_error = max(max_trace_error, abs(float(np.sum(eig_desc)) - 1.0))
        upper = (8.0 / 7.0) * full_desc[:-1]
        lower = (8.0 / 7.0) * full_desc[1:]
        violations = np.maximum(lower - eig_desc, 0.0) + np.maximum(eig_desc - upper, 0.0)
        v = float(np.max(violations))
        max_interlacing_violation = max(max_interlacing_violation, v)
        n_violations += int(v > 1e-10)
    return {
        "max_trace_abs_error_from_one": max_trace_error,
        "max_interlacing_violation": max_interlacing_violation,
        "composition_spectra_violating_interlacing_at_1e-10": n_violations,
        "interlacing_formula_descending": "(8/7)*p_sorted[i] >= lambda_i(G) >= (8/7)*p_sorted[i+1], i=0..6",
    }


def permutation_diagnostic(
    rows: list[dict[str, Any]], x: np.ndarray, target_col: int, rng: np.random.Generator
) -> dict[str, Any]:
    by_multiset: dict[tuple[int, ...], tuple[int, ...]] = {}
    for row in rows:
        counts = tuple(int(v) for v in row["counts"])
        by_multiset.setdefault(tuple(sorted(counts)), counts)
    max_eig_error = 0.0
    all_mass_ranges: list[float] = []
    checked = 0
    example: dict[str, Any] | None = None
    best_range = -1.0
    for multiset, original in sorted(by_multiset.items()):
        base = calc_spectral(list(original), x, target_col, calculate_t95=False)
        base_eig = np.asarray(base["eigenvalues_ascending"])
        base_mass = float(base["target_min_mass"])
        sampled_masses = [base_mass]
        for _ in range(PERMUTATION_CHECKS_PER_MULTISET):
            permuted = rng.permutation(np.asarray(multiset, dtype=np.int64)).tolist()
            spectral = calc_spectral(permuted, x, target_col, calculate_t95=False)
            err = float(np.max(np.abs(base_eig - spectral["eigenvalues_ascending"])) )
            max_eig_error = max(max_eig_error, err)
            sampled_masses.append(float(spectral["target_min_mass"]))
            checked += 1
        mass_range = max(sampled_masses) - min(sampled_masses)
        all_mass_ranges.append(mass_range)
        if mass_range > best_range:
            best_range = mass_range
            example = {
                "count_multiset_sorted": list(multiset),
                "baseline_pattern_order_counts": list(original),
                "target_min_eigenspace_mass_sampled_min": float(min(sampled_masses)),
                "target_min_eigenspace_mass_sampled_max": float(max(sampled_masses)),
                "target_min_eigenspace_mass_sampled_range": float(mass_range),
                "checked_permutations_plus_baseline": len(sampled_masses),
                "unique_permutation_count": math.factorial(8)
                // math.prod(math.factorial(n) for n in __import__("collections").Counter(multiset).values()),
            }
    return {
        "n_unique_count_multisets": len(by_multiset),
        "random_permutations_checked": checked,
        "max_full_spectrum_abs_difference": max_eig_error,
        "count_multisets_with_sampled_target_min_mass_range_over_1e-6": sum(v > 1e-6 for v in all_mass_ranges),
        "max_sampled_target_min_mass_range": best_range,
        "example_target_mass_changes_under_count_permutation": example,
    }


def exhaustive_permutation_example(rows: list[dict[str, Any]], x: np.ndarray, target_col: int) -> dict[str, Any]:
    """Exhaustively enumerate pattern assignments for the richest observed multiset."""
    candidates: dict[tuple[int, ...], tuple[int, ...]] = {}
    for row in rows:
        counts = tuple(int(v) for v in row["counts"])
        candidates.setdefault(tuple(sorted(counts)), counts)
    if not candidates:
        return {}
    multiset = max(candidates, key=lambda c: math.factorial(8) // math.prod(math.factorial(n) for n in __import__("collections").Counter(c).values()))
    assignments = sorted(set(itertools.permutations(multiset)))
    base = calc_spectral(list(assignments[0]), x, target_col, calculate_t95=False)
    base_eig = np.asarray(base["eigenvalues_ascending"])
    masses: list[float] = []
    max_eig_error = 0.0
    for assignment in assignments:
        spectral = calc_spectral(list(assignment), x, target_col, calculate_t95=False)
        masses.append(float(spectral["target_min_mass"]))
        max_eig_error = max(
            max_eig_error,
            float(np.max(np.abs(base_eig - spectral["eigenvalues_ascending"]))),
        )
    return {
        "count_multiset_sorted": list(multiset),
        "pattern_assignments_exhaustively_checked": len(assignments),
        "unique_permutation_count": len(assignments),
        "max_full_spectrum_abs_difference": max_eig_error,
        "target_min_eigenspace_mass_min": float(min(masses)),
        "target_min_eigenspace_mass_max": float(max(masses)),
        "target_min_eigenspace_mass_range": float(max(masses) - min(masses)),
        "arrangement_with_min_target_mass": list(assignments[int(np.argmin(masses))]),
        "arrangement_with_max_target_mass": list(assignments[int(np.argmax(masses))]),
    }


def read_ntk_summary() -> dict[str, Any]:
    analysis = json.loads(NTK_ANALYSIS.read_text(encoding="utf-8"))
    trajectories = [
        json.loads(line)
        for line in NTK_TRAJECTORIES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    snapshot_keys = sorted({key for rec in trajectories for snap in rec["snapshots"] for key in snap})
    return {
        "analysis_json": {
            "n_total": analysis.get("n_total"),
            "n_grok": analysis.get("n_grok"),
            "ntk_drift_median": analysis.get("leg1_rich_is_real", {}).get("ntk_drift_median"),
            "spearman_drift_onset": analysis.get("leg2_movement_does_not_drive_onset", {}).get("spearman_drift_onset"),
            "spearman_initcond_onset": analysis.get("leg3_init_kernel_conditioning_schedules_onset", {}).get("spearman_initcond_onset"),
            "spearman_trainfree_vs_ntk_excite_step100": analysis.get("leg4_trainfree_proxies_engaged_kernel", {}).get("spearman_trainfree_vs_ntk_excite_step100"),
        },
        "trajectory_count": len(trajectories),
        "snapshot_count_per_trajectory_min": min(len(r["snapshots"]) for r in trajectories),
        "snapshot_count_per_trajectory_max": max(len(r["snapshots"]) for r in trajectories),
        "snapshot_fields": snapshot_keys,
        "trajectory_top_level_fields": sorted({k for r in trajectories for k in r}),
        "contains_raw_logits_or_predictions": any(
            any(k in rec for k in ("logits", "predictions", "outputs", "model_state", "checkpoint"))
            for rec in trajectories
        ),
        "contains_target_projected_ntk_spectrum": any(
            any(k in snap for k in ("eigenvalues", "eigenvectors", "target_mode_weights", "target_projection"))
            for rec in trajectories
            for snap in rec["snapshots"]
        ),
    }


def read_scalar_accuracy_trajectory_summary() -> dict[str, Any]:
    data = json.loads(PARITY_TEASER_CURVES.read_text(encoding="utf-8"))
    curves = [curve for arm in data["arms"] for curve in arm["curves"]]
    keys = sorted({key for curve in curves for key in curve})
    point_counts = [len(curve.get("test_acc", [])) for curve in curves]
    return {
        "path": str(PARITY_TEASER_CURVES.relative_to(ROOT)),
        "sha256": sha256(PARITY_TEASER_CURVES),
        "arm_labels": [arm["label"] for arm in data["arms"]],
        "seeds_per_arm": int(data["seeds"]),
        "curve_count": len(curves),
        "curve_fields": keys,
        "test_accuracy_points_per_curve_min": min(point_counts),
        "test_accuracy_points_per_curve_max": max(point_counts),
        "contains_raw_logits_or_predictions": any(
            key in keys for key in ("logits", "predictions", "outputs", "model_state", "checkpoint")
        ),
    }


def e2_pair_diagnostic(path: Path, x: np.ndarray, target_col: int) -> dict[str, Any]:
    """Read the frozen geometry manifest only; never read E2 outcomes or reselect."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if tuple(manifest.get("invariants", {}).get("support", [])) != (0, 3, 7):
        raise ValueError("Unexpected support in frozen E2 geometry manifest")
    pairs: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    for pair in manifest["minimum_count_matched_pairs"]:
        pair_id = int(pair["pair"])
        arms: dict[str, Any] = {}
        for arm in ("low", "high"):
            comp = pair[arm]
            counts = [int(v) for v in comp["counts"]]
            spectral = calc_spectral(counts, x, target_col)
            conditioning_error = float(
                comp["conditioning"]
                - (spectral["lambda_min"] + RIDGE_IN_RECORDED_CONDITIONING)
            )
            arms[arm] = {
                "counts": counts,
                "manifest_conditioning": float(comp["conditioning"]),
                "recomputed_lambda_min": spectral["lambda_min"],
                "conditioning_reconstruction_error": conditioning_error,
                "min_count": int(comp["min_count"]),
                "second_count": int(comp["second_count"]),
                "coverage": float(comp["coverage"]),
                "label_balance": float(comp["label_balance"]),
                "target_min_mass": spectral["target_min_mass"],
                "target_min_multiplicity": spectral["lambda_min_multiplicity"],
                "target_low2_mass": spectral["target_low2_mass"],
                "target_modal_time_constant_wd_0_01": spectral[
                    "target_modal_time_constant_wd_0_01"
                ],
                "target_inverse_eigenvalue_moment": spectral[
                    "target_inverse_eigenvalue_moment"
                ],
                "target_t95_modal_response_wd_0_01": spectral[
                    "target_t95_modal_response_wd_0_01"
                ],
                "target_weighted_mean_eigenvalue": spectral[
                    "target_weighted_mean_eigenvalue"
                ],
                "eigenvalues_ascending": spectral["eigenvalues_ascending"].tolist(),
                "eigenspace_groups": spectral["eigenspace_groups"],
            }
            flat = {
                "dataset": "e2_geometry",
                "cid": f"pair{pair_id}_{arm}",
                "pair": pair_id,
                "arm": arm,
                "composition_key": ",".join(map(str, counts)),
                "counts": counts,
                "event_count": None,
                "event_rate": None,
                "rmst_steps": None,
                "event_conditional_mean_onset": None,
                "event_conditional_median_onset": None,
                "coverage": float(comp["coverage"]),
                "stored_conditioning": float(comp["conditioning"]),
                "stored_conditioning_minus_recomputed_plus_ridge": conditioning_error,
                "eigenvalues_ascending": spectral["eigenvalues_ascending"].tolist(),
                "eigenspace_groups": spectral["eigenspace_groups"],
            }
            for key, value in spectral.items():
                if key not in {"gram", "eigenvalues_ascending", "eigenspace_groups"}:
                    flat[key] = value
            flat_rows.append(flat)
        lo = arms["low"]
        hi = arms["high"]
        pairs.append(
            {
                "pair": pair_id,
                "conditioning_ratio_manifest": float(pair["conditioning_ratio"]),
                "matching_distance_manifest": float(pair["matching_distance"]),
                "low": lo,
                "high": hi,
                "delta_high_minus_low": {
                    "lambda_min": hi["recomputed_lambda_min"] - lo["recomputed_lambda_min"],
                    "target_min_mass": hi["target_min_mass"] - lo["target_min_mass"],
                    "target_low2_mass": hi["target_low2_mass"] - lo["target_low2_mass"],
                    "target_modal_time_constant_wd_0_01": hi[
                        "target_modal_time_constant_wd_0_01"
                    ] - lo["target_modal_time_constant_wd_0_01"],
                    "target_t95_modal_response_wd_0_01": hi[
                        "target_t95_modal_response_wd_0_01"
                    ] - lo["target_t95_modal_response_wd_0_01"],
                },
                "target_modal_time_ratio_high_over_low": hi[
                    "target_modal_time_constant_wd_0_01"
                ] / lo["target_modal_time_constant_wd_0_01"],
            }
        )
    dt = [p["delta_high_minus_low"]["target_modal_time_constant_wd_0_01"] for p in pairs]
    dm = [p["delta_high_minus_low"]["target_min_mass"] for p in pairs]
    return {
        "manifest_path": str(path.relative_to(ROOT)),
        "manifest_sha256": sha256(path),
        "selection_stage": manifest.get("stage"),
        "training_outcomes_read": False,
        "selection_or_pairing_modified": False,
        "n_pairs": len(pairs),
        "minimum_count_matched_pairs": pairs,
        "summary": {
            "all_pairs_have_same_min_count": all(
                p["low"]["min_count"] == p["high"]["min_count"] for p in pairs
            ),
            "n_pairs_high_arm_target_modal_time_larger": int(sum(v > 0 for v in dt)),
            "median_target_modal_time_delta_high_minus_low": float(np.median(dt)),
            "n_pairs_high_arm_target_min_mass_larger": int(sum(v > 0 for v in dm)),
            "median_target_min_mass_delta_high_minus_low": float(np.median(dm)),
            "max_abs_conditioning_reconstruction_error": float(
                max(abs(a["conditioning_reconstruction_error"]) for p in pairs for a in (p["low"], p["high"]))
            ),
        },
        "per_arm_rows": flat_rows,
    }


def shared_composition_diagnostic(
    main: list[dict[str, Any]], dense: list[dict[str, Any]], input_data: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    main_by_counts = {tuple(r["counts"]): r for r in main}
    dense_by_counts = {tuple(r["counts"]): r for r in dense}
    shared = sorted(set(main_by_counts) & set(dense_by_counts))
    main_raw = input_data["main"]["records"]
    dense_raw = input_data["dense"]["records"]
    outcome_maps: dict[str, dict[tuple[int, int], tuple[Any, Any]]] = {}
    for name, records in (("main", main_raw), ("dense", dense_raw)):
        cmap = {int(c["cid"]): tuple(int(v) for v in c["counts"]) for c in input_data[name]["compositions"]}
        outcome_maps[name] = {
            (cmap[int(r["cid"])], int(r["seed"])): (int(r["event"]), r.get("onset"))
            for r in records
        }
    matched = 0
    mismatched = 0
    for counts in shared:
        for seed in range(8):
            a = outcome_maps["main"].get((counts, seed))
            b = outcome_maps["dense"].get((counts, seed))
            if a is not None and b is not None:
                matched += 1
                mismatched += int(a != b)
    return {
        "shared_exact_count_vectors": len(shared),
        "main_unique_count_vectors": len(main_by_counts),
        "dense_unique_count_vectors": len(dense_by_counts),
        "dense_count_vectors_not_in_main": len(set(dense_by_counts) - set(main_by_counts)),
        "shared_seed_run_pairs_compared": matched,
        "shared_seed_run_outcome_mismatches_event_or_onset": mismatched,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_compositions": len(rows),
        "n_runs": sum(int(r["n_seeds"]) for r in rows),
        "n_events": sum(int(r["event_count"]) for r in rows),
        "overall_event_rate": sum(int(r["event_count"]) for r in rows) / sum(int(r["n_seeds"]) for r in rows),
        "event_rate_mean_across_compositions": float(np.mean([r["event_rate"] for r in rows])),
        "rmst_median_steps": float(np.median([r["rmst_steps"] for r in rows])),
        "lambda_min_range": [float(min(r["lambda_min"] for r in rows)), float(max(r["lambda_min"] for r in rows))],
        "target_min_mass_range": [float(min(r["target_min_mass"] for r in rows)), float(max(r["target_min_mass"] for r in rows))],
        "target_min_mass_zero_compositions": int(sum(r["target_min_mass"] < 1e-8 for r in rows)),
        "target_min_mass_below_0_01_compositions": int(sum(r["target_min_mass"] < 0.01 for r in rows)),
        "target_low2_mass_median": float(np.median([r["target_low2_mass"] for r in rows])),
        "target_modal_time_range": [
            float(min(r["target_modal_time_constant_wd_0_01"] for r in rows)),
            float(max(r["target_modal_time_constant_wd_0_01"] for r in rows)),
        ],
        "max_abs_stored_conditioning_reconstruction_error": float(
            max(abs(r["stored_conditioning_minus_recomputed_plus_ridge"]) for r in rows)
        ),
        "all_full_rank": all(bool(r["full_rank"]) for r in rows),
    }


def csv_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        rec = {k: v for k, v in r.items() if k not in {"counts", "eigenvalues_ascending", "eigenspace_groups"}}
        rec["counts_by_pattern_code_0_to_7"] = ";".join(map(str, r["counts"]))
        rec["eigenvalues_ascending_json"] = json.dumps(r["eigenvalues_ascending"], separators=(",", ":"))
        rec["target_spectral_masses_by_eigenspace_json"] = json.dumps(
            r["eigenspace_groups"], ensure_ascii=False, separators=(",", ":")
        )
        out.append(rec)
    return out


def fnum(v: float | None, digits: int = 3) -> str:
    return "NA" if v is None or not np.isfinite(float(v)) else f"{float(v):.{digits}f}"


def report_text(result: dict[str, Any]) -> str:
    main = result["datasets"]["main"]
    dense = result["datasets"]["dense"]
    dense_new = result["datasets"]["dense_new_only"]
    shared = result["shared_compositions"]
    spectral_check = result["spectral_constraints"]
    perm = result["permutation_diagnostic"]
    ntk = result["existing_ntk_trajectory"]
    scalar_traj = result["existing_scalar_accuracy_trajectory"]
    e2 = result["frozen_e2_pair_geometry"]
    target_mean = result["target_weighted_mean_eigenvalue_check"]
    zero_projection_examples = result["zero_target_min_projection_examples"]
    zero_example_text = ", ".join(
        "{} cid{} codes={} label={}".format(
            r["dataset"], r["cid"], r["minimum_count_pattern_codes"], r["minimum_pattern_target_labels"][0]
        )
        for r in zero_projection_examples
    )
    lines = [
        "# E1 target-mode analysis on frozen sparse-parity compositions",
        "",
        "## Scope and normalization",
        "",
        "CPU-only reanalysis of the two frozen decisive-parity JSON files; no training or GPU calls. The support is `(0,3,7)`, so the target is the single three-bit character `χ_{0,3,7}` and the full support basis has seven nonempty Walsh characters. For the 8 support patterns, the script reconstructs the same training Gram as the source implementation: each of the seven ±1 columns is divided by `√7`, then `G=ZᵀZ/n=Xᵀdiag(p)X/7`. Stored conditioning is `λmin(G)+1e−8`; the reconstruction discrepancy is at most `%.3g` (main) and `%.3g` (dense)." % (
            main["summary"]["max_abs_stored_conditioning_reconstruction_error"],
            dense["summary"]["max_abs_stored_conditioning_reconstruction_error"],
        ),
        "",
        "The primary target-weighted predictor is `Σ_j w_j/(μ_j+0.01)`, where `w_j` is squared target coefficient energy in eigenspace `j` and `0.01` is the frozen parity weight decay. This is a target-energy-weighted modal relaxation time under the paper's fixed-feature ODE; it is a ranking proxy, not an absolute grok-onset prediction. Repeated eigenvalues are handled by projector mass `‖P_j e_target‖²`. The low-spectrum summary is projector energy in the bottom two eigenvalues, including an entire tied eigenspace at the boundary. RMST is Kaplan–Meier restricted mean through 15,000 steps. Each statistical row is one count composition; eight seeds are first reduced to an event rate, RMST, and event-conditional onset summary.",
        "",
        "## Results",
        "",
        f"- Main: {main['summary']['n_compositions']} compositions, {main['summary']['n_runs']} runs, {main['summary']['n_events']} events; dense: {dense['summary']['n_compositions']} compositions, {dense['summary']['n_runs']} runs, {dense['summary']['n_events']} events.",
        f"- Main target mass in the minimum eigenspace ranges {main['summary']['target_min_mass_range'][0]:.4f}–{main['summary']['target_min_mass_range'][1]:.4f}; {main['summary']['target_min_mass_zero_compositions']} compositions have <1e−8 mass and {main['summary']['target_min_mass_below_0_01_compositions']} have <0.01. Dense ranges {dense['summary']['target_min_mass_range'][0]:.4f}–{dense['summary']['target_min_mass_range'][1]:.4f}; {dense['summary']['target_min_mass_zero_compositions']} composition has <1e−8 mass.",
        f"- The three near-zero projection cases have simple minimum eigenspaces from two equal minimum-count patterns with identical target labels: {zero_example_text}. In pattern coordinates the minimum-mode eigenvector is `Qᵀ(e_r−e_s)/√2`; matching target labels make its coefficient on `χ_{{0,3,7}}` exactly zero.",
        "",
        "Composition-level Spearman correlations (95% percentile intervals resample compositions, not seeds):",
        "",
        "| Dataset | Outcome | n compositions | λmin ρ (95% CI) | target modal time ρ (95% CI) | difference in expected-direction ρ (95% CI) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dname, dlabel in (("main", "Main"), ("dense", "Dense"), ("dense_new_only", "Dense, excluding 11 shared compositions")):
        ds = result["datasets"][dname]
        for outcome, label in (("event_rate", "event rate"), ("rmst_steps", "RMST"), ("event_conditional_mean_onset", "mean onset among event compositions")):
            comp = ds["associations"][outcome]["primary_pair_comparison"]
            lam = comp["lambda_min"]
            targ = comp["target_modal_time_constant_wd_0_01"]
            ci = comp["target_minus_lambda_bootstrap_95_ci"]
            lines.append(
                f"| {dlabel} | {label} | {comp['n_compositions']} | {fnum(lam['spearman_rho'])} ({fnum(lam['bootstrap_95_ci'][0])}, {fnum(lam['bootstrap_95_ci'][1])}) | {fnum(targ['spearman_rho'])} ({fnum(targ['bootstrap_95_ci'][0])}, {fnum(targ['bootstrap_95_ci'][1])}) | {fnum(comp['target_minus_lambda_direction_aligned_rho'])} ({fnum(ci[0])}, {fnum(ci[1])}) |"
            )
    lines += [
        "",
        "The difference column compares direction-aligned Spearman strengths: larger `λmin` is expected to mean higher event rate/lower times; larger target modal time is expected to mean lower event rate/higher times. Positive values favor the target-weighted predictor. Intervals describe composition resampling within these selected composition banks, not a population-sampling guarantee. Event-conditional onset uses only compositions with at least one observed event; RMST and event rate include every composition.",
        "",
        f"The target mass in the minimum eigenspace alone is only weakly associated with outcomes: event-rate ρ={result['datasets']['main']['associations']['event_rate']['target_min_mass']['spearman_rho']:.3f} (main), {result['datasets']['dense']['associations']['event_rate']['target_min_mass']['spearman_rho']:.3f} (dense); RMST ρ={result['datasets']['main']['associations']['rmst_steps']['target_min_mass']['spearman_rho']:.3f}, {result['datasets']['dense']['associations']['rmst_steps']['target_min_mass']['spearman_rho']:.3f}. The target-weighted arithmetic mean eigenvalue is fixed at 1/7 for every composition (maximum numerical error {target_mean['max_abs_error_from_1_over_7']:.2g}), because it equals the normalized target diagonal `e_targetᵀGe_target`; spectral distribution or inverse moments carry the varying target information.",
        "",
        "### Count-permutation constraint",
        "",
        "Let `X` be the 8×7 non-DC Walsh matrix, `Q=X/√8`, and `p` the normalized eight-pattern count vector. Then `QᵀQ=I`, `QQᵀ=I−11ᵀ/8`, and `G=(8/7)Qᵀdiag(p)Q`. Any permutation matrix `P` of pattern-count assignments fixes `1`, hence `PQ=QO` for an orthogonal 7×7 `O`; therefore the permuted Gram is `OᵀGO`. The full eigenvalue spectrum depends only on the multiset of eight counts, not their assignment to patterns. Equivalently, its eigenvalues obey the compression interlacing bounds `8p_sorted[i]/7 ≥ λ_i(G) ≥ 8p_sorted[i+1]/7` in descending order. Numerical checks: max trace error %.2g; max interlacing violation %.2g across %d compositions; maximum spectrum difference %.2g after %d sampled count permutations across %d distinct count multisets. The exhaustive representative sweep checked %d assignments and found target minimum-eigenspace mass range %.4f–%.4f while the spectrum stayed within %.2g. Thus target orientation can vary while the entire spectrum stays fixed; a worst-case minimum eigenvalue is not automatically target-aligned." % (
            spectral_check["max_trace_abs_error_from_one"],
            spectral_check["max_interlacing_violation"],
            sum(result["datasets"][x]["summary"]["n_compositions"] for x in ("main", "dense")),
            perm["max_full_spectrum_abs_difference"],
            perm["random_permutations_checked"],
            perm["n_unique_count_multisets"],
            result["exhaustive_permutation_example"]["pattern_assignments_exhaustively_checked"],
            result["exhaustive_permutation_example"]["target_min_eigenspace_mass_min"],
            result["exhaustive_permutation_example"]["target_min_eigenspace_mass_max"],
            result["exhaustive_permutation_example"]["max_full_spectrum_abs_difference"],
        ),
        "",
        f"The dense file shares {shared['shared_exact_count_vectors']} exact count vectors with the main file; {shared['shared_seed_run_pairs_compared']} corresponding seed runs were compared, with {shared['shared_seed_run_outcome_mismatches_event_or_onset']} event/onset mismatches. The dense-only sensitivity analysis retains all {dense_new['summary']['n_compositions']} nonshared count vectors as a separate composition-level bank. The full main and dense files are both kept in the CSV/JSON.",
        "",
        "### Frozen E2 geometry manifest: target projection only",
        "",
        f"The read-only geometry manifest contains {e2['n_pairs']} preselected minimum-count-matched pairs. No training outcomes were read, and neither pair selection nor the manifest was changed. Across the pairs, target modal time is larger in the high-`λmin` arm for {e2['summary']['n_pairs_high_arm_target_modal_time_larger']}/{e2['n_pairs']} pairs (median high-minus-low {e2['summary']['median_target_modal_time_delta_high_minus_low']:.3f}); target minimum-eigenspace mass is larger in the high arm for {e2['summary']['n_pairs_high_arm_target_min_mass_larger']}/{e2['n_pairs']} (median difference {e2['summary']['median_target_min_mass_delta_high_minus_low']:.4f}). These are frozen geometry checks only, not outcome evidence.",
        "",
        "| Pair | λmin low → high | target mass in minimum eigenspace low → high | target modal time low → high | target low-2 mass low → high |",
        "|---:|---:|---:|---:|---:|",
    ]
    for pair in e2["minimum_count_matched_pairs"]:
        lines.append(
            f"| {pair['pair']} | {pair['low']['recomputed_lambda_min']:.5f} → {pair['high']['recomputed_lambda_min']:.5f} | {pair['low']['target_min_mass']:.4f} → {pair['high']['target_min_mass']:.4f} | {pair['low']['target_modal_time_constant_wd_0_01']:.2f} → {pair['high']['target_modal_time_constant_wd_0_01']:.2f} | {pair['low']['target_low2_mass']:.4f} → {pair['high']['target_low2_mass']:.4f} |"
        )
    lines += [
        "",
        "## What current training artifacts support",
        "",
        f"The NTK artifact has {ntk['trajectory_count']} trajectories and {ntk['snapshot_count_per_trajectory_min']}–{ntk['snapshot_count_per_trajectory_max']} scalar snapshots per trajectory. Saved fields are `{', '.join(ntk['snapshot_fields'])}`; no raw logits/predictions/checkpoints and no target-projected NTK eigenvalues/eigenvectors are present. Existing analysis reports initial NTK conditioning–onset Spearman ρ={ntk['analysis_json']['spearman_initcond_onset']:.3f}, drift–onset ρ={ntk['analysis_json']['spearman_drift_onset']:.3f}, and training-free Walsh excite versus step-100 NTK excite ρ={ntk['analysis_json']['spearman_trainfree_vs_ntk_excite_step100']:.3f}. These support an early-kernel conditioning association, but cannot reveal the actual MLP's target-output Walsh modal coefficients over training. A separate parity-teaser artifact has {scalar_traj['curve_count']} scalar test-accuracy trajectories ({scalar_traj['seeds_per_arm']} seeds per arm), with {scalar_traj['test_accuracy_points_per_curve_min']}–{scalar_traj['test_accuracy_points_per_curve_max']} evaluation points per curve and fields `{', '.join(scalar_traj['curve_fields'])}`; it also contains no raw outputs. The decisive parity files contain only composition/seed-level onset, event, maximum step, and best test accuracy.",
        "",
        "## Interpretation and boundary",
        "",
        "The analysis identifies whether the target character itself loads on the weak eigenspaces and whether a target-weighted fixed-feature timescale tracks outcomes better than `λmin`. It does not establish that the trained MLP follows those modal trajectories or that the association is causal. The seven non-DC characters span the mean-zero subspace; including the DC/bias character gives all functions of the three support bits. This defines the full-rank design certificate, but does not prove that the nonlinear MLP must recover every non-DC character. A target-only design has a constant one-dimensional Gram because `χ_S²=1`, so it cannot encode the observed composition-dependent spectrum. Actual output-mode evidence would require saved test-set logits/predictions (or checkpoints plus exact evaluation inputs) at training steps and projection of those outputs onto the Walsh basis.",
        "",
        "## Reproduction",
        "",
        "From the project root in PowerShell: `conda activate all-in-rag`; set `$env:OMP_NUM_THREADS='2'`, `$env:MKL_NUM_THREADS='2'`, `$env:OPENBLAS_NUM_THREADS='2'`; then run `python rebuttal/analysis/target_modes.py`. The script verifies the active interpreter is the caller's environment, reads only frozen results, and writes `target_modes_results.json`, `target_modes_compositions.csv`, and this report under `rebuttal/results/`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    if "all-in-rag" not in sys.executable.lower():
        raise RuntimeError(f"Activate conda environment all-in-rag first; active Python: {sys.executable}")
    missing = [str(p) for p in [*INPUTS.values(), NTK_ANALYSIS, NTK_TRAJECTORIES, PARITY_TEASER_CURVES, E2_MANIFEST] if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required frozen inputs missing: " + ", ".join(missing))
    data = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in INPUTS.items()}
    support = data["main"]["support"]
    x, masks = walsh_rows(len(support))
    target_mask = (1 << len(support)) - 1
    target_col = masks.index(target_mask)
    rng = np.random.default_rng(SEED)

    main_rows = load_dataset("main", INPUTS["main"], x, target_col)
    dense_rows = load_dataset("dense", INPUTS["dense"], x, target_col)
    print("Loaded frozen compositions; computing composition-level associations.", flush=True)
    shared_diag = shared_composition_diagnostic(main_rows, dense_rows, data)
    main_keys = {tuple(r["counts"]) for r in main_rows}
    dense_new_rows = [r for r in dense_rows if tuple(r["counts"]) not in main_keys]
    datasets: dict[str, dict[str, Any]] = {}
    for name, rows in (("main", main_rows), ("dense", dense_rows), ("dense_new_only", dense_new_rows)):
        datasets[name] = {
            "summary": summarize_rows(rows),
            "associations": association_table(rows, rng),
        }
    all_rows = main_rows + dense_rows
    spectral_constraints = validate_interlacing_and_trace(all_rows)
    print("Associations complete; checking Walsh spectral constraints and pattern permutations.", flush=True)
    perm_diagnostic = permutation_diagnostic(all_rows, x, target_col, rng)
    exhaustive = exhaustive_permutation_example(all_rows, x, target_col)
    ntk = read_ntk_summary()
    scalar_trajectory = read_scalar_accuracy_trajectory_summary()
    e2_geometry = e2_pair_diagnostic(E2_MANIFEST, x, target_col)

    result: dict[str, Any] = {
        "analysis": "E1 target-weighted Walsh spectral analysis of frozen sparse-parity compositions",
        "generated_utc_date": "2026-10-25",
        "no_training": True,
        "gpu_used": False,
        "thread_limit": 2,
        "sources": {
            name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
            for name, path in INPUTS.items()
        },
        "ntk_sources": {
            "analysis": {"path": str(NTK_ANALYSIS.relative_to(ROOT)), "sha256": sha256(NTK_ANALYSIS)},
            "trajectories": {"path": str(NTK_TRAJECTORIES.relative_to(ROOT)), "sha256": sha256(NTK_TRAJECTORIES)},
        },
        "scalar_accuracy_trajectory_source": {
            "path": str(PARITY_TEASER_CURVES.relative_to(ROOT)),
            "sha256": sha256(PARITY_TEASER_CURVES),
        },
        "analysis_script": {"path": str(Path(__file__).resolve().relative_to(ROOT)), "sha256": sha256(Path(__file__).resolve())},
        "e2_geometry_manifest": {
            "path": str(E2_MANIFEST.relative_to(ROOT)),
            "sha256": sha256(E2_MANIFEST),
        },
        "method": {
            "support": support,
            "target_character": "chi_{0,3,7}",
            "pattern_code_order": "binary code over support positions in listed order; codes 0..7",
            "walsh_columns": [f"chi_mask_{m}" for m in masks],
            "target_column_index_zero_based": target_col,
            "feature_column_normalization": "each of 7 +/-1 columns divided by sqrt(7)",
            "gram_normalization": "G=Z.T@Z/n = X.T@diag(counts/n)@X/7; trace(G)=1",
            "stored_conditioning_ridge": RIDGE_IN_RECORDED_CONDITIONING,
            "eigenspace_tolerance": {"rtol": EIG_RTOL, "atol": EIG_ATOL},
            "primary_target_weighted_predictor": "sum_j w_j/(mu_j+0.01), w_j=||P_j e_target||^2; fixed-feature modal time constant with parity weight decay 0.01",
            "weight_decay": WEIGHT_DECAY,
            "low_spectrum_definition": "target projector mass in the bottom two eigenvalues; include a full tied eigenspace at the rank-2 boundary",
            "composition_statistical_unit": True,
            "association_uncertainty": "percentile bootstrap resampling compositions; seeds are aggregated within composition and are not resampled as independent composition units",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "rmst_horizon_steps": 15000,
            "event_conditional_onset_note": "computed only for compositions with at least one event; every composition remains in event-rate and RMST outcomes",
        },
        "datasets": datasets,
        "shared_compositions": shared_diag,
        "spectral_constraints": spectral_constraints,
        "target_weighted_mean_eigenvalue_check": {
            "theoretical_value": 1.0 / 7.0,
            "max_abs_error_from_1_over_7": float(
                max(abs(float(r["target_weighted_mean_eigenvalue"]) - 1.0 / 7.0) for r in all_rows)
            ),
        },
        "zero_target_min_projection_examples": [
            {
                "dataset": r["dataset"],
                "cid": r["cid"],
                "counts": r["counts"],
                "lambda_min": r["lambda_min"],
                "lambda_min_multiplicity": r["lambda_min_multiplicity"],
                "target_min_mass": r["target_min_mass"],
                "minimum_count_pattern_codes": r["minimum_count_pattern_codes"],
                "minimum_pattern_target_labels": r["minimum_pattern_target_labels"],
            }
            for r in all_rows
            if r["target_min_mass"] < 1e-8
        ],
        "permutation_diagnostic": perm_diagnostic,
        "exhaustive_permutation_example": exhaustive,
        "frozen_e2_pair_geometry": e2_geometry,
        "existing_ntk_trajectory": ntk,
        "existing_scalar_accuracy_trajectory": scalar_trajectory,
        "per_composition": all_rows,
        "limitations": [
            "Target-weighted predictors come from a frozen linear design Gram, not from the trained MLP's empirical NTK eigenvectors or output coefficients.",
            "The target-weighted time constant is a ranking proxy; no trained-network causal effect is established.",
            "Bootstrap intervals resample the selected compositions and do not generalize beyond the composition banks by themselves.",
            "The dense file shares exact count vectors with the main file; dense-only rows are also reported separately.",
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    flat = csv_rows(all_rows + e2_geometry["per_arm_rows"])
    fields = list(dict.fromkeys(k for row in flat for k in row))
    with CSV_OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)
    REPORT_OUT.write_text(report_text(result), encoding="utf-8")

    print(f"Wrote {JSON_OUT.relative_to(ROOT)}")
    print(f"Wrote {CSV_OUT.relative_to(ROOT)}")
    print(f"Wrote {REPORT_OUT.relative_to(ROOT)}")
    print("Interpreter:", os.sys.executable)
    print("Main summary:", json.dumps(datasets["main"]["summary"], ensure_ascii=False))
    print("Dense summary:", json.dumps(datasets["dense"]["summary"], ensure_ascii=False))
    print("Shared count vectors:", shared_diag["shared_exact_count_vectors"])
    print("Permutation max spectral error:", perm_diagnostic["max_full_spectrum_abs_difference"])


if __name__ == "__main__":
    main()
