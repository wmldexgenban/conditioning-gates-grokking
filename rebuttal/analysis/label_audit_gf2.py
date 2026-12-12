"""New CPU-only symbolic support-recovery analysis for the A2 label question.

Materializes the frozen count-vector training inputs using the original seed
generator, then solves the affine parity system by GF(2) elimination. The solver
receives only X and y; target support is compared after solving. No test or
validation data, neural-network training, or GPU is used.

Run after activating ``all-in-rag``. Outputs are confined to
rebuttal/results/label_audit_provenance/.
"""
from __future__ import annotations

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "2"

import hashlib
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {
    "v1_28": {
        "path": ROOT / "results/decisive_parity/parity_decisive.json",
        "builder_source": ROOT / "_parity_decisive.py",
    },
    "headline_v2_43": {
        "path": ROOT / "results/decisive_parity_v2/parity_decisive_v2.json",
        "builder_source": ROOT / "_parity_decisive_v2.py",
    },
    "dense_v2_75": {
        "path": ROOT / "results/decisive_parity_v2/parity_decisive_dense.json",
        "builder_source": ROOT / "_parity_decisive_v2.py",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def build_original_training_xy(counts, n_bits: int, support, seed: int):
    """Match _parity_decisive.py:44-61 and _parity_decisive_v2.py:48-63."""
    rng = np.random.default_rng(seed)
    support_list = list(support)
    k = len(support_list)
    total = int(np.sum(counts))
    inputs = rng.integers(0, 2, size=(total, n_bits), dtype=np.int64)
    row = 0
    for code in range(1 << k):
        bits = [(code >> j) & 1 for j in range(k)]
        for _ in range(int(counts[code])):
            inputs[row, support_list] = bits
            row += 1
    inputs = inputs[rng.permutation(total)]
    labels = np.mod(np.sum(inputs[:, support_list], axis=1), 2).astype(np.uint8)
    return inputs.astype(np.uint8), labels


def gf2_rank(matrix):
    """Return GF(2) row rank without using target information."""
    work = np.asarray(matrix, dtype=np.uint8).copy() & 1
    n_rows, n_cols = work.shape
    pivot_row = 0
    for col in range(n_cols):
        candidates = np.flatnonzero(work[pivot_row:, col])
        if candidates.size == 0:
            continue
        selected = pivot_row + int(candidates[0])
        if selected != pivot_row:
            work[[pivot_row, selected]] = work[[selected, pivot_row]]
        rows = np.flatnonzero(work[:, col])
        rows = rows[rows != pivot_row]
        work[rows] ^= work[pivot_row]
        pivot_row += 1
        if pivot_row == n_rows:
            break
    return pivot_row


def solve_affine_parity_from_xy(inputs, labels):
    """Solve A theta = y over GF(2), with theta=[16 weights, intercept]."""
    x = np.asarray(inputs, dtype=np.uint8) & 1
    y = np.asarray(labels, dtype=np.uint8).reshape(-1) & 1
    n_rows, n_bits = x.shape
    design = np.concatenate([x, np.ones((n_rows, 1), dtype=np.uint8)], axis=1)
    n_variables = design.shape[1]
    augmented = np.concatenate([design, y[:, None]], axis=1)

    pivot_row = 0
    pivot_columns = []
    for col in range(n_variables):
        candidates = np.flatnonzero(augmented[pivot_row:, col])
        if candidates.size == 0:
            continue
        selected = pivot_row + int(candidates[0])
        if selected != pivot_row:
            augmented[[pivot_row, selected]] = augmented[[selected, pivot_row]]
        rows = np.flatnonzero(augmented[:, col])
        rows = rows[rows != pivot_row]
        augmented[rows] ^= augmented[pivot_row]
        pivot_columns.append(col)
        pivot_row += 1
        if pivot_row == n_rows:
            break

    coefficient_rank = len(pivot_columns)
    inconsistent_rows = np.flatnonzero(
        np.all(augmented[:, :n_variables] == 0, axis=1) & (augmented[:, -1] == 1)
    )
    consistent = inconsistent_rows.size == 0
    unique = consistent and coefficient_rank == n_variables
    solution = None
    if unique:
        solution = np.zeros(n_variables, dtype=np.uint8)
        for row, col in enumerate(pivot_columns):
            solution[col] = augmented[row, -1]
    train_predictions = None
    train_accuracy = None
    if solution is not None:
        train_predictions = (design @ solution) & 1
        train_accuracy = float(np.mean(train_predictions == y))

    return {
        "n_rows": int(n_rows),
        "n_bits": int(n_bits),
        "n_variables_including_intercept": int(n_variables),
        "coefficient_design_rank_gf2": int(coefficient_rank),
        "coefficient_design_full_column_rank": bool(coefficient_rank == n_variables),
        "system_consistent": bool(consistent),
        "unique_solution": bool(unique),
        "solution_weights": solution[:-1].astype(int).tolist() if solution is not None else None,
        "solution_intercept": int(solution[-1]) if solution is not None else None,
        "training_accuracy": train_accuracy,
        "n_inconsistent_zero_rows": int(inconsistent_rows.size),
    }


def count_vector_signature(counts):
    return tuple(int(x) for x in counts)


def audit_dataset(name, spec, all_seeds=True):
    data_path = spec["path"]
    source_path = spec["builder_source"]
    data = json.loads(data_path.read_text(encoding="utf-8"))
    n_bits = int(data["n_bits"])
    support_for_generator_and_posthoc_check = tuple(data["support"])
    stored_seeds = int(data["seeds"])
    seeds = list(range(stored_seeds)) if all_seeds else [0]
    comp_summaries = []
    count_to_cids = defaultdict(list)

    for comp in data["compositions"]:
        cid = int(comp["cid"])
        counts = np.asarray(comp["counts"], dtype=np.int64)
        count_to_cids[count_vector_signature(counts)].append(cid)
        seed_rows = []
        for seed in seeds:
            x, y = build_original_training_xy(counts, n_bits, support_for_generator_and_posthoc_check, seed)

            # The GF(2) solver's complete input is precisely the raw training X,y.
            solve = solve_affine_parity_from_xy(x, y)

            # Truth is consulted only after the solve has returned.
            recovered_support = (
                [idx for idx, weight in enumerate(solve["solution_weights"] or []) if weight]
                if solve["solution_weights"] is not None
                else None
            )
            recovered_intercept = solve["solution_intercept"]
            solve["recovered_support_posthoc"] = recovered_support
            solve["recovered_support_matches_truth_posthoc"] = (
                tuple(recovered_support) == tuple(sorted(support_for_generator_and_posthoc_check))
                if recovered_support is not None
                else False
            )
            solve["intercept_matches_truth_posthoc"] = recovered_intercept == 0 if unique_or_none(solve) else False

            # Confirm the materialized sample contains the exact prescribed support-pattern counts.
            k = len(support_for_generator_and_posthoc_check)
            codes = x[:, list(support_for_generator_and_posthoc_check)] @ (1 << np.arange(k))
            observed_counts = np.bincount(codes, minlength=1 << k)
            solve["pattern_counts_match_frozen_vector"] = bool(np.array_equal(observed_counts, counts))
            solve["cid"] = cid
            solve["seed"] = int(seed)
            solve["training_xy_sha256"] = sha256_bytes(
                np.asarray(x.shape, dtype=np.int64).tobytes() + x.tobytes() + y.tobytes()
            )
            if seed == 0:
                solve["seed0_xy_sha256"] = solve["training_xy_sha256"]
            seed_rows.append(solve)

        comp_summaries.append(
            {
                "cid": cid,
                "n_training_rows": int(sum(counts)),
                "conditioning_from_frozen_metadata": float(comp["conditioning"]),
                "coverage_from_frozen_metadata": float(comp["coverage"]),
                "seed_runs": seed_rows,
            }
        )

    all_seed_rows = [row for comp in comp_summaries for row in comp["seed_runs"]]
    seed0_rows = [row["seed_runs"][0] for row in comp_summaries]
    summary = {
        "compositions": len(comp_summaries),
        "seeds_checked_per_composition": seeds,
        "training_samples_per_composition": sorted({row["n_training_rows"] for row in comp_summaries}),
        "seed0": {
            "compositions_with_rank_17": sum(
                row["coefficient_design_rank_gf2"] == 17 for row in seed0_rows
            ),
            "compositions_consistent": sum(bool(row["system_consistent"]) for row in seed0_rows),
            "compositions_with_unique_affine_solution": sum(bool(row["unique_solution"]) for row in seed0_rows),
            "compositions_recovering_true_support_posthoc": sum(
                bool(row["recovered_support_matches_truth_posthoc"]) for row in seed0_rows
            ),
            "compositions_with_exact_fit": sum(row["training_accuracy"] == 1.0 for row in seed0_rows),
            "all_pattern_counts_reproduced": all(row["pattern_counts_match_frozen_vector"] for row in seed0_rows),
        },
        "all_original_seeds": {
            "training_samples_checked": len(all_seed_rows),
            "full_rank_systems": sum(row["coefficient_design_rank_gf2"] == 17 for row in all_seed_rows),
            "consistent_systems": sum(bool(row["system_consistent"]) for row in all_seed_rows),
            "unique_affine_solutions": sum(bool(row["unique_solution"]) for row in all_seed_rows),
            "posthoc_true_support_recoveries": sum(
                bool(row["recovered_support_matches_truth_posthoc"]) for row in all_seed_rows
            ),
            "exact_training_fits": sum(row["training_accuracy"] == 1.0 for row in all_seed_rows),
            "all_pattern_counts_reproduced": all(
                row["pattern_counts_match_frozen_vector"] for row in all_seed_rows
            ),
        },
    }

    return {
        "input": {
            "path": str(data_path.relative_to(ROOT)),
            "sha256": sha256_file(data_path),
            "builder_source_path": str(source_path.relative_to(ROOT)),
            "builder_source_sha256": sha256_file(source_path),
            "n_bits": n_bits,
            "network_seeds_in_frozen_data": stored_seeds,
            "frozen_network_runs": int(len(data["records"])),
            "frozen_training_size": int(data["train_size"]),
        },
        "hypothesis_class": {
            "model": "unknown affine parity over all input bits",
            "number_of_bit_weights": n_bits,
            "intercept_included": True,
            "unknown_support_size": True,
            "number_of_possible_affine_functions": str(2 ** (n_bits + 1)),
            "solver": "Gauss-Jordan elimination over GF(2), no support enumeration",
            "solver_inputs": ["the training X matrix", "the corresponding training y vector"],
            "validation_or_test_labels_given_to_solver": False,
            "neural_network_training_or_gpu_used": False,
            "support_truth_used_for_solving_or_selecting_solution": False,
            "support_truth_used_by_data_generator_and_after_solve_check": True,
        },
        "summary": summary,
        "per_composition": comp_summaries,
    }


def unique_or_none(result):
    return bool(result["unique_solution"])


def overlap_audit(dataset_results):
    signatures = {}
    for name, spec in DATASETS.items():
        raw = json.loads(spec["path"].read_text(encoding="utf-8"))
        signatures[name] = defaultdict(list)
        for comp in raw["compositions"]:
            signatures[name][count_vector_signature(comp["counts"])].append(int(comp["cid"]))
    output = {}
    all_signature_sets = [set(values) for values in signatures.values()]
    all_count_seed_sets = [
        {(signature, seed) for signature in mapping for seed in range(
            int(json.loads(DATASETS[name]["path"].read_text(encoding="utf-8"))["seeds"])
        )}
        for name, mapping in signatures.items()
    ]
    output["overall"] = {
        "total_dataset_composition_rows": sum(sum(len(cids) for cids in mapping.values()) for mapping in signatures.values()),
        "unique_exact_count_vectors_across_all_three_datasets": len(set().union(*all_signature_sets)),
        "count_vectors_shared_by_all_three_datasets": len(set.intersection(*all_signature_sets)),
        "listed_dataset_seed_rows": sum(
            len(json.loads(spec["path"].read_text(encoding="utf-8"))["compositions"])
            * int(json.loads(spec["path"].read_text(encoding="utf-8"))["seeds"])
            for spec in DATASETS.values()
        ),
        "unique_count_vector_seed_pairs_across_all_three_datasets": len(set().union(*all_count_seed_sets)),
        "count_vector_seed_pairs_shared_by_all_three_datasets": len(
            set.intersection(*all_count_seed_sets)
        ),
        "within_dataset_duplicate_compositions": {
            name: sum(max(len(cids) - 1, 0) for cids in mapping.values())
            for name, mapping in signatures.items()
        },
    }
    names = list(signatures)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            shared = sorted(set(signatures[left]).intersection(signatures[right]))
            output[f"{left}__vs__{right}"] = {
                "n_shared_exact_count_vectors": len(shared),
                "shared_count_vector_cids": [
                    {left: signatures[left][sig], right: signatures[right][sig]}
                    for sig in shared
                ],
            }

    # Mark exact X,y overlap for the seed-0 samples, independently of composition IDs.
    by_name = {}
    for name, result in dataset_results.items():
        by_name[name] = {
            row["seed0_xy_sha256"]: row["cid"]
            for comp in result["per_composition"]
            for row in comp["seed_runs"]
            if row["seed"] == 0 and row.get("seed0_xy_sha256")
        }
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            shared_hashes = sorted(set(by_name[left]).intersection(by_name[right]))
            output[f"{left}__vs__{right}"]["n_shared_seed0_Xy_samples"] = len(shared_hashes)
            output[f"{left}__vs__{right}"]["shared_seed0_Xy_cids"] = [
                {left: by_name[left][digest], right: by_name[right][digest]}
                for digest in shared_hashes
            ]
            all_left = {
                row["training_xy_sha256"]: (comp["cid"], row["seed"])
                for comp in dataset_results[left]["per_composition"]
                for row in comp["seed_runs"]
            }
            all_right = {
                row["training_xy_sha256"]: (comp["cid"], row["seed"])
                for comp in dataset_results[right]["per_composition"]
                for row in comp["seed_runs"]
            }
            shared_all_hashes = sorted(set(all_left).intersection(all_right))
            output[f"{left}__vs__{right}"]["n_shared_all_seed_Xy_samples"] = len(shared_all_hashes)
            output[f"{left}__vs__{right}"]["shared_all_seed_Xy_cids"] = [
                {
                    left: {"cid": all_left[digest][0], "seed": all_left[digest][1]},
                    right: {"cid": all_right[digest][0], "seed": all_right[digest][1]},
                }
                for digest in shared_all_hashes
            ]
    return output


def main():
    results = {name: audit_dataset(name, spec, all_seeds=True) for name, spec in DATASETS.items()}
    report = {
        "experiment": "NEW this rebuttal turn: GF(2) support recovery from original training X,y",
        "analysis_date": "2026-10-25",
        "runtime": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "device": "CPU only; no GPU context or model training",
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
        "method": {
            "sample_reconstruction": "same deterministic build_from_counts algorithm as original decisive training scripts; seed 0 is the original seed-0 training X,y for the stored count vector",
            "solver_uses": "only original train X,y, with a 16-bit coefficient vector and a free intercept",
            "data_are_reconstructed_from_frozen_count_vectors": True,
            "no_extra_validation_or_test_examples": True,
            "no_validation_or_test_labels_used": True,
            "truth_only_used_for_posthoc_recovery_rate": True,
            "scope_limit": "The hypothesis class remains affine parity over the known 16 input coordinates; this does not test arbitrary unknown circuits.",
        },
        "datasets": results,
        "composition_overlap": overlap_audit(results),
    }
    output_path = ROOT / "rebuttal/results/label_audit_provenance/label_audit_gf2_seed0_and_all_seeds.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output_path.relative_to(ROOT)}")
    for name, item in results.items():
        summary = item["summary"]
        print(
            f"{name}: seed0={summary['seed0']['compositions_recovering_true_support_posthoc']}/{summary['compositions']} "
            f"rank17={summary['seed0']['compositions_with_rank_17']}/{summary['compositions']}; "
            f"all-seed recovery={summary['all_original_seeds']['posthoc_true_support_recoveries']}/"
            f"{summary['all_original_seeds']['training_samples_checked']}"
        )


if __name__ == "__main__":
    main()
