"""CPU-only audit of A2 support-label provenance and A3 capstone selection.

Run after activating ``all-in-rag``. This script only reads frozen inputs and
writes its own JSON under rebuttal/results/label_audit_provenance/.
"""
from __future__ import annotations

import os

# Keep deterministic linear algebra small and CPU-bounded before importing NumPy.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "2"

import argparse
import hashlib
import itertools
import json
import math
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parity_conditioning import parity_conditioning


V1_PATH = ROOT / "results/decisive_parity/parity_decisive.json"
CACHED_PATH = ROOT / "results/oracle_free/oracle_free.json"
ORACLE_SCRIPT = ROOT / "_oracle_free.py"
CAPSTONE = {
    "chain": {
        "data": ROOT / "results/capstone_v3/capstone_v3.json",
        "copy": ROOT / "supplementary/data/capstone_v3/capstone_v3.json",
        "pairs": ((0, 1), (1, 2), (2, 3)),
        "dedup_cond_round": 5,
    },
    "star": {
        "data": ROOT / "results/capstone_task2/capstone_task2.json",
        "copy": ROOT / "supplementary/data/capstone_task2/capstone_task2.json",
        "pairs": ((0, 1), (0, 2), (0, 3)),
        "dedup_cond_round": 6,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parity_counts(counts, n_bits: int, support, seed: int):
    """Match _oracle_free.py:35-50, including the synthetic teacher labels."""
    rng = np.random.default_rng(seed)
    support = tuple(support)
    total = int(sum(counts))
    x = rng.integers(0, 2, size=(total, n_bits), dtype=np.int64)
    row = 0
    for code in range(1 << len(support)):
        bits = [(code >> j) & 1 for j in range(len(support))]
        for _ in range(int(counts[code])):
            x[row, list(support)] = bits
            row += 1
    x = x[rng.permutation(total)]
    y = np.mod(np.sum(x[:, list(support)], axis=1), 2)
    return x, y


def estimate_support_heldout(x, y, max_k=4, val_frac=0.3, acc_bar=0.99):
    """Mirror _oracle_free.py:53-78; count how many subsets are actually scored."""
    n = x.shape[1]
    n_train = int(len(x) * (1 - val_frac))
    x_train, x_val = x[:n_train], x[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]
    best_overall = (None, 0.0, max_k)
    n_candidates = 0
    evaluated_by_degree = {}
    for k in range(1, max_k + 1):
        best_acc, best_set = 0.0, None
        degree_count = 0
        for subset in itertools.combinations(range(n), k):
            degree_count += 1
            pred_train = np.mod(np.sum(x_train[:, list(subset)], axis=1), 2)
            flip = np.mean(pred_train == y_train) < 0.5
            pred_val = np.mod(np.sum(x_val[:, list(subset)], axis=1), 2)
            if flip:
                pred_val = 1 - pred_val
            acc = np.mean(pred_val == y_val)
            if acc > best_acc:
                best_acc, best_set = acc, subset
        n_candidates += degree_count
        evaluated_by_degree[str(k)] = degree_count
        if best_acc > best_overall[1]:
            best_overall = (best_set, best_acc, k)
        if best_acc >= acc_bar:
            return best_set, float(best_acc), k, n_candidates, evaluated_by_degree
    return (*best_overall, n_candidates, evaluated_by_degree)


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)

    def residual(a, b):
        design = np.c_[np.ones_like(b), b]
        beta, *_ = np.linalg.lstsq(design, a, rcond=None)
        return a - design @ beta

    ex, ey = residual(rx, rz), residual(ry, rz)
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
        return 0.0
    return float(np.corrcoef(ex, ey)[0, 1])


def cluster_bootstrap_partial(cells, x_key, y_key, z_key, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    ids = list(cells)
    values = []
    for _ in range(n_boot):
        pick = rng.choice(len(ids), size=len(ids), replace=True)
        xs, ys, zs = [], [], []
        for index in pick:
            for row in cells[ids[index]]:
                xs.append(row[x_key])
                ys.append(row[y_key])
                zs.append(row[z_key])
        if len(set(np.round(zs, 6))) < 2:
            continue
        values.append(partial_spearman(np.array(xs), np.array(ys), np.array(zs)))
    values = np.array(values)
    return [
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
        float(np.median(values)),
    ]


def verdict_summary(rows):
    cond = np.array([row["cond_est"] for row in rows])
    cond_oracle = np.array([row["conditioning"] for row in rows])
    cov = np.array([row["coverage"] for row in rows])
    onset = np.array([row["onset_c"] for row in rows])
    event = np.array([row["event"] for row in rows])
    cells = defaultdict(list)
    for row in rows:
        cells[row["cid"]].append(
            {"cond": row["cond_est"], "cov": row["coverage"], "onset": row["onset_c"]}
        )
    return {
        "n_runs": len(rows),
        "n_compositions": len(cells),
        "n_events": int(event.sum()),
        "est_vs_oracle_conditioning_spearman": float(spearmanr(cond, cond_oracle).statistic),
        "partial_cond_est_given_cov_onset": partial_spearman(cond, onset, cov),
        "partial_cov_given_cond_est_onset": partial_spearman(cov, onset, cond),
        "partial_cond_est_given_cov_event": partial_spearman(cond, event.astype(float), cov),
        "partial_cov_given_cond_est_event": partial_spearman(cov, event.astype(float), cond),
        "boot_cond_est_ci": cluster_bootstrap_partial(cells, "cond", "onset", "cov"),
        "boot_cov_ci": cluster_bootstrap_partial(cells, "cov", "onset", "cond"),
    }


def audit_a2():
    data = json.loads(V1_PATH.read_text(encoding="utf-8"))
    cached = json.loads(CACHED_PATH.read_text(encoding="utf-8"))
    n_bits = int(data["n_bits"])
    true_support = tuple(data["support"])
    composition_map = {item["cid"]: item for item in data["compositions"]}
    first_count_vector = next(iter(composition_map.values()))["counts"]
    n_train_rows = int(sum(first_count_vector))
    per_composition = {}
    condition_by_cid = {}
    estimated_by_cid = {}
    candidates_total = 0

    for cid, comp in composition_map.items():
        x, y = build_parity_counts(comp["counts"], n_bits, true_support, seed=0)
        estimated, val_acc, degree, n_candidates, candidates_by_degree = estimate_support_heldout(x, y)
        condition = parity_conditioning(x, tuple(sorted(estimated))) if estimated else float("nan")
        matches = tuple(sorted(estimated)) == true_support if estimated else False
        condition_by_cid[cid] = condition
        estimated_by_cid[cid] = estimated
        candidates_total += n_candidates
        per_composition[str(cid)] = {
            "n_labeled_rows": int(len(y)),
            "n_search_training_labels": int(len(y) * 0.7),
            "n_validation_labels": int(len(y) - int(len(y) * 0.7)),
            "estimated_support": list(estimated) if estimated else None,
            "selected_degree": int(degree),
            "validation_accuracy": float(val_acc),
            "candidates_evaluated": int(n_candidates),
            "candidates_by_degree": candidates_by_degree,
            "matches_true_support": bool(matches),
            "estimated_conditioning": float(condition),
            "oracle_conditioning_from_frozen_record": float(comp["conditioning"]),
            "coverage": float(comp["coverage"]),
        }

    analysis_rows = []
    for frozen_row in data["records"]:
        row = dict(frozen_row)
        row["onset_c"] = row["onset"] if row["event"] == 1 else row["max_step"]
        row["cond_est"] = condition_by_cid[row["cid"]]
        analysis_rows.append(row)
    all_rows = [row for row in analysis_rows if math.isfinite(row["cond_est"])]
    recovered_cids = {
        cid for cid, estimate in estimated_by_cid.items() if tuple(sorted(estimate or ())) == true_support
    }
    recovered_rows = [row for row in all_rows if row["cid"] in recovered_cids]

    all_summary = verdict_summary(all_rows)
    recovered_summary = verdict_summary(recovered_rows)

    cached_recovered = cached.get("verdict_recovered_subset", {})
    cached_all = cached.get("verdict_estimated_circuit", {})
    comparisons = {
        "n_compositions_matches": len(per_composition) == cached.get("n_compositions"),
        "n_recovered_matches": len(recovered_cids) == cached.get("n_recovered"),
        "recovered_n_runs_matches": recovered_summary["n_runs"] == cached_recovered.get("n_runs"),
        "recovered_n_events_matches": recovered_summary["n_events"] == cached_recovered.get("n_events"),
        "recovered_conditioning_partial_abs_diff": abs(
            recovered_summary["partial_cond_est_given_cov_onset"]
            - cached_recovered.get("partial_cond_est_given_cov_onset", float("nan"))
        ),
        "recovered_coverage_partial_abs_diff": abs(
            recovered_summary["partial_cov_given_cond_est_onset"]
            - cached_recovered.get("partial_cov_given_cond_est_onset", float("nan"))
        ),
        "all_conditioning_partial_abs_diff": abs(
            all_summary["partial_cond_est_given_cov_onset"]
            - cached_all.get("partial_cond_est_given_cov_onset", float("nan"))
        ),
        "all_coverage_partial_abs_diff": abs(
            all_summary["partial_cov_given_cond_est_onset"]
            - cached_all.get("partial_cov_given_cond_est_onset", float("nan"))
        ),
    }

    max_candidates = sum(math.comb(n_bits, k) for k in range(1, 5))
    return {
        "input": {
            "path": str(V1_PATH.relative_to(ROOT)),
            "sha256": sha256(V1_PATH),
            "cached_output_path": str(CACHED_PATH.relative_to(ROOT)),
            "cached_output_sha256": sha256(CACHED_PATH),
            "source_path": str(ORACLE_SCRIPT.relative_to(ROOT)),
            "source_sha256": sha256(ORACLE_SCRIPT),
            "data_version": "v1: results/decisive_parity/parity_decisive.json",
        },
        "protocol": {
            "n_bits": n_bits,
            "true_support_used_by_generator": list(true_support),
            "compositions": len(composition_map),
            "network_runs_in_frozen_input": len(data["records"]),
            "network_runs_per_composition": int(data["seeds"]),
            "training_count_vector_size_per_composition": n_train_rows,
            "reconstructed_labeled_rows_per_composition": n_train_rows,
            "search_training_labels_per_composition": int(n_train_rows * 0.7),
            "search_validation_labels_per_composition": int(
                n_train_rows - int(n_train_rows * 0.7)
            ),
            "candidate_support_degrees": [1, 2, 3, 4],
            "max_candidate_supports_per_composition": max_candidates,
            "actual_candidate_evaluations_across_compositions": candidates_total,
            "acceptance_rule": "first degree with best validation accuracy >= 0.99; otherwise best candidate over degrees 1..4",
            "support_search_seed": 0,
            "validation_fraction": 0.3,
            "independent_uniform_test_used_for_support_selection": False,
            "independent_uniform_test_outcomes_used_in_association": True,
            "labels_are_external_or_additional": False,
            "notes": [
                "The cache has no rowwise X,y tensor; this deterministically replays the training source's seed-0 builder for each frozen count vector. It is not an aggregate of the six network runs or an extra sample.",
                "The 70% split sets candidate parity orientation; candidates are ranked and thresholded using the 30% labels.",
                "The original uniform test set is not loaded by the support search; the later association reads onset/event records that were computed from those network test evaluations.",
                "A non-matching estimated support still receives a finite min-eigenvalue score on its own 1-4-bit Walsh feature design.",
                "The reported headline filters compositions by matches_true_support, which requires comparing estimates with the known target support.",
                "No alternative run omitting the 30% validation labels is present in this script or cached result.",
            ],
        },
        "per_composition": per_composition,
        "all_28_unfiltered_estimated_circuit_verdict": all_summary,
        "oracle_match_filtered_headline_verdict": {
            **recovered_summary,
            "selected_composition_ids": sorted(recovered_cids),
            "selection_uses_true_support_match": True,
        },
        "cached_result_reproduction": {
            "numeric_tolerance": 1e-8,
            "comparisons": comparisons,
            "all_numeric_metrics_reproduce_within_tolerance": all(
                value < 1e-8 for key, value in comparisons.items() if key.endswith("abs_diff")
            ),
        },
    }


def composition_feature_matrix(pairs):
    phi = []
    for code in range(16):
        bits = np.array([(code >> j) & 1 for j in range(4)], dtype=np.int64)
        phi.append(np.array([bits[a] & bits[b] for a, b in pairs]))
    phi = np.stack(phi, axis=0)
    phi_pm = 1.0 - 2.0 * phi
    columns = []
    for degree in range(1, 4):
        for subset in itertools.combinations(range(3), degree):
            columns.append(np.prod(phi_pm[:, list(subset)], axis=1))
    return np.stack(columns, axis=1) / np.sqrt(7)


def composition_stats(counts, matrix):
    counts = np.asarray(counts, dtype=np.float64)
    p = counts / counts.sum()
    present = p > 0
    entropy = -np.sum(p[present] * np.log(p[present]))
    coverage = float(np.exp(entropy) / 16)
    gram = (matrix * p[:, None]).T @ matrix
    conditioning = float(np.linalg.eigvalsh(gram).min() + 1e-8)
    rank = int(np.linalg.matrix_rank(matrix[present]))
    return conditioning, coverage, rank


def counts_from_probability(p, train=768):
    p = np.asarray(p, dtype=np.float64)
    counts = np.maximum(np.round(p * (train - 16)).astype(np.int64), 0)
    counts[(p > 1e-9) & (counts < 1)] = 1
    while counts.sum() > train:
        counts[int(np.argmax(counts))] -= 1
    while counts.sum() < train:
        counts[int(np.argmax(np.where(counts > 0, p, -1.0)))] += 1
    return counts


def reproduce_capstone_configs(pairs, dedup_cond_round):
    matrix = composition_feature_matrix(pairs)
    phi = []
    for code in range(16):
        bits = np.array([(code >> j) & 1 for j in range(4)], dtype=np.int64)
        phi.append(np.array([bits[a] & bits[b] for a, b in pairs]))
    phi = np.stack(phi, axis=0)
    collinear = [code for code in range(16) if phi[code, 0] == phi[code, 1]]
    others = [code for code in range(16) if code not in collinear]
    if len(pairs) == 3 and pairs[0] == (0, 1) and pairs[1] == (1, 2):
        collinear = [code for code in range(16) if phi[code, 0] == phi[code, 1]]
    elif pairs == ((0, 1), (0, 2), (0, 3)):
        collinear = [code for code in range(16) if phi[code, 0] == phi[code, 1] == phi[code, 2]]
        others = [code for code in range(16) if code not in collinear]

    rng = np.random.default_rng(7)
    pool = []

    def add(counts):
        cond, cov, rank = composition_stats(counts, matrix)
        if rank == 7:
            pool.append((counts.astype(np.int64), cond, cov))

    for _ in range(6000):
        alpha = float(np.exp(rng.uniform(np.log(0.05), np.log(12.0))))
        add(counts_from_probability(rng.dirichlet(np.full(16, alpha))))
    for _ in range(6000):
        p = np.zeros(16)
        base = rng.dirichlet(np.full(len(collinear), rng.uniform(2.0, 20.0)))
        if pairs == ((0, 1), (1, 2), (2, 3)):
            p[collinear] = base * (1.0 - rng.uniform(0.0, 0.35))
        else:
            leak = rng.uniform(0.0, 0.35)
            p[collinear] = base * (1.0 - leak)
        leak = rng.uniform(0.0, 0.35) if pairs == ((0, 1), (1, 2), (2, 3)) else leak
        if leak > 1e-6:
            p[others] = rng.dirichlet(np.full(len(others), rng.uniform(0.5, 8.0))) * leak
        add(counts_from_probability(p / p.sum()))
    for _ in range(6000):
        k = int(rng.integers(7, 11))
        subset = rng.choice(16, size=k, replace=False)
        p = np.zeros(16)
        p[subset] = rng.dirichlet(np.full(k, rng.uniform(4.0, 40.0)))
        add(counts_from_probability(p))

    picked = []
    for lo, hi in zip((0.55, 0.66, 0.77), (0.66, 0.77, 0.88)):
        cell = [item for item in pool if lo <= item[2] < hi]
        if len(cell) < 9:
            continue
        cell.sort(key=lambda item: item[1])
        indices = np.unique(np.round(np.linspace(0, len(cell) - 1, 9)).astype(int))
        for index in indices:
            picked.append(cell[index])
    full = [item for item in pool if item[2] >= 0.93]
    if full:
        full.sort(key=lambda item: -item[2])
        indices = np.unique(np.round(np.linspace(0, len(full) - 1, 3)).astype(int))
        for index in indices:
            picked.append(full[index])
    seen, output = set(), []
    for counts, cond, cov in picked:
        key = (round(cond, dedup_cond_round), round(cov, 4))
        if key in seen:
            continue
        seen.add(key)
        output.append((counts, cond, cov))
    output.sort(key=lambda item: (item[2], item[1]))
    return output, matrix


def audit_capstone(name, spec):
    data_path = spec["data"]
    copy_path = spec["copy"]
    data = json.loads(data_path.read_text(encoding="utf-8"))
    reproduced, matrix = reproduce_capstone_configs(spec["pairs"], spec["dedup_cond_round"])
    stored = data["compositions"]
    reconstructed_equal = len(reproduced) == len(stored)
    if reconstructed_equal:
        for idx, (counts, cond, cov) in enumerate(reproduced):
            row = stored[idx]
            if (
                not np.array_equal(counts, np.asarray(row["counts"], dtype=np.int64))
                or abs(cond - row["conditioning"]) > 1e-8
                or abs(cov - row["coverage"]) > 1e-8
            ):
                reconstructed_equal = False
                break

    by_cid = defaultdict(list)
    for record in data["records"]:
        by_cid[record["cid"]].append(record)
    summary = []
    for row in stored:
        counts = np.asarray(row["counts"], dtype=np.int64)
        _, _, rank = composition_stats(counts, matrix)
        records = by_cid[row["cid"]]
        events = sum(int(record["event"]) for record in records)
        summary.append(
            {
                "cid": int(row["cid"]),
                "n_nonzero_configurations": int(np.count_nonzero(counts)),
                "design_rank": rank,
                "coverage": float(row["coverage"]),
                "conditioning": float(row["conditioning"]),
                "n_seeds": len(records),
                "n_events": events,
                "coverage_at_least_0_72": bool(row["coverage"] >= 0.72),
                "full_coverage_anchor_at_least_0_90": bool(row["coverage"] >= 0.90),
            }
        )

    high = [row for row in summary if row["coverage_at_least_0_72"]]
    zero = [row for row in high if row["n_events"] == 0]
    positive = [row for row in high if row["n_events"] > 0]
    max_zero_cond = max((row["conditioning"] for row in zero), default=None)
    min_positive_cond = min((row["conditioning"] for row in positive), default=None)
    separation = (
        max_zero_cond is not None
        and min_positive_cond is not None
        and max_zero_cond < min_positive_cond
    )
    rho = float(
        spearmanr(
            [row["conditioning"] for row in high],
            [row["n_events"] / row["n_seeds"] for row in high],
        ).statistic
    ) if high else float("nan")
    ranks = [row["design_rank"] for row in summary]
    nonzero = [row["n_nonzero_configurations"] for row in summary]
    return {
        "input": {
            "path": str(data_path.relative_to(ROOT)),
            "sha256": sha256(data_path),
            "supplementary_copy_path": str(copy_path.relative_to(ROOT)),
            "supplementary_copy_sha256": sha256(copy_path) if copy_path.exists() else None,
            "supplementary_copy_matches": copy_path.exists() and sha256(copy_path) == sha256(data_path),
            "source_sampler_reconstruction_matches_stored_compositions": reconstructed_equal,
        },
        "stored_run_metadata": {
            "compositions": len(stored),
            "runs": len(data["records"]),
            "train_size": data["train_size"],
            "steps": data["steps"],
            "seeds": data["seeds"],
            "source_sampler_seed_used_for_reconstruction": 7,
        },
        "rank_vs_configuration_presence": {
            "all_compositions_rank_7": all(rank == 7 for rank in ranks),
            "rank_histogram": {str(rank): ranks.count(rank) for rank in sorted(set(ranks))},
            "compositions_with_all_16_configurations": sum(value == 16 for value in nonzero),
            "minimum_configurations_present": min(nonzero),
            "compositions_missing_configurations": [
                row for row in summary if row["n_nonzero_configurations"] < 16
            ],
        },
        "observed_gate_split_coverage_ge_0_72": {
            "composition_count": len(high),
            "composition_ids": [row["cid"] for row in high],
            "includes_full_coverage_anchors": any(row["coverage"] >= 0.90 for row in high),
            "n_zero_event_compositions": len(zero),
            "n_positive_event_compositions": len(positive),
            "max_conditioning_among_zero_event_compositions": max_zero_cond,
            "min_conditioning_among_positive_event_compositions": min_positive_cond,
            "single_any_seed_event_separation_in_observed_sample": bool(separation),
            "open_conditioning_cutoff_interval": [max_zero_cond, min_positive_cond]
            if separation
            else None,
            "spearman_conditioning_vs_eight_seed_event_rate": rho,
        },
        "per_composition": summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="rebuttal/results/label_audit_provenance/label_audit_provenance.json",
    )
    args = parser.parse_args()
    output_path = ROOT / args.out
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "audit": "A2 label provenance and A3 capstone threshold/sample provenance",
        "runtime": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "device": "CPU only; no model training",
            "thread_limits": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
        },
        "A2": audit_a2(),
        "A3": {name: audit_capstone(name, spec) for name, spec in CAPSTONE.items()},
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output_path.relative_to(ROOT)}")
    print(
        "A2: recovered={}/{} headline={} runs/{} events; all-28 conditioning|coverage={:+.3f}, coverage|conditioning={:+.3f}".format(
            report["A2"]["oracle_match_filtered_headline_verdict"]["n_compositions"],
            report["A2"]["protocol"]["compositions"],
            report["A2"]["oracle_match_filtered_headline_verdict"]["n_runs"],
            report["A2"]["oracle_match_filtered_headline_verdict"]["n_events"],
            report["A2"]["all_28_unfiltered_estimated_circuit_verdict"]["partial_cond_est_given_cov_onset"],
            report["A2"]["all_28_unfiltered_estimated_circuit_verdict"]["partial_cov_given_cond_est_onset"],
        )
    )
    for name, item in report["A3"].items():
        gate = item["observed_gate_split_coverage_ge_0_72"]
        rank = item["rank_vs_configuration_presence"]
        print(
            f"A3 {name}: source_matches={item['input']['source_sampler_reconstruction_matches_stored_compositions']}; "
            f"rank7={rank['all_compositions_rank_7']}; all16={rank['compositions_with_all_16_configurations']}/{item['stored_run_metadata']['compositions']}; "
            f"cov>=.72 n={gate['composition_count']}; cutoff={gate['open_conditioning_cutoff_interval']}"
        )


if __name__ == "__main__":
    main()
