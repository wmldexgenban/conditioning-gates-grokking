"""Outcome analysis for the frozen E5 target-alignment experiment.

This analysis never starts training.  It refuses to inspect seed outcomes until
the training JSON reports a complete 256-run grid.  Geometry and training data
are independently reconstructed from the frozen count vectors; affine GF(2)
recovery receives only each reconstructed training X,y pair.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_MANIFEST = ROOT / "rebuttal/results/target_alignment_design.json"
DEFAULT_TRAINING = ROOT / "rebuttal/results/target_alignment_training.json"
DEFAULT_OUTDIR = ROOT / "rebuttal/results"
SOURCE_NOTE_PATH = ROOT / "rebuttal/results/target_alignment_source_note.json"
SUPPORT = (0, 3, 7)
N_BITS = 16
N_TRAIN = 512
N_TEST = 1024
N_SEEDS = tuple(range(8))
N_PAIRS = 16
N_GROUPS = 32
N_RUNS = 256
BUDGET = 15_000
WEIGHT_DECAY = 0.01
ONSET_THRESHOLD = 0.95
ONSET_WINDOW = 3
TAU = 15_000
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20261025
EIG_RTOL = 1e-8
EIG_ATOL = 1e-10
GEOMETRY_TOL = 2e-12

MASKS = tuple(sorted(range(1, 8), key=lambda mask: (mask.bit_count(), mask)))
PATTERN_BITS = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(np.int64)
WALSH = np.asarray([
    [(-1.0) ** ((code & mask).bit_count()) for mask in MASKS]
    for code in range(8)
], dtype=np.float64) / math.sqrt(7.0)
TARGET_COLUMN = MASKS.index(0b111)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha256(array: np.ndarray) -> str:
    """Match target_alignment_runner.array_hash exactly."""
    arr = np.ascontiguousarray(array)
    digest = hashlib.sha256(str(arr.dtype).encode() + str(arr.shape).encode())
    digest.update(arr.tobytes())
    return digest.hexdigest()


def gram_from_counts(counts: list[int] | np.ndarray) -> np.ndarray:
    values = np.asarray(counts, dtype=np.float64)
    if values.shape != (8,) or values.sum() <= 0:
        raise ValueError("Expected eight support-pattern counts with positive total")
    probabilities = values / values.sum()
    gram = WALSH.T @ (probabilities[:, None] * WALSH)
    return (gram + gram.T) * 0.5


def eigenspace_projector_masses(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    target_column: int,
) -> list[dict[str, Any]]:
    """Aggregate target mass over each whole (near-)degenerate eigenspace."""
    groups: list[list[int]] = []
    for index, value in enumerate(eigenvalues):
        if not groups:
            groups.append([index])
            continue
        previous = float(eigenvalues[groups[-1][-1]])
        tolerance = EIG_ATOL + EIG_RTOL * max(abs(float(value)), abs(previous))
        if abs(float(value) - previous) <= tolerance:
            groups[-1].append(index)
        else:
            groups.append([index])

    rows: list[dict[str, Any]] = []
    for indices in groups:
        mass = float(np.sum(np.square(eigenvectors[target_column, indices])))
        rows.append({
            "eigenvalue_mean": float(np.mean(eigenvalues[indices])),
            "eigenvalue_min": float(eigenvalues[indices[0]]),
            "eigenvalue_max": float(eigenvalues[indices[-1]]),
            "multiplicity": len(indices),
            "q_projector_mass": mass,
            "eigenvalue_indices": indices,
        })
    total = sum(row["q_projector_mass"] for row in rows)
    if not math.isfinite(total) or total <= 0:
        raise ArithmeticError("Target projector masses do not have positive finite total")
    for row in rows:
        row["q_projector_mass"] /= total
    return rows


def spectral_geometry(counts: list[int] | np.ndarray) -> dict[str, Any]:
    count_array = np.asarray(counts, dtype=np.int64)
    gram = gram_from_counts(count_array)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    groups = eigenspace_projector_masses(eigenvalues, eigenvectors, TARGET_COLUMN)
    tau_projector = float(sum(
        row["q_projector_mass"] / (row["eigenvalue_mean"] + WEIGHT_DECAY)
        for row in groups
    ))
    target = np.eye(gram.shape[0], dtype=np.float64)[:, TARGET_COLUMN]
    tau_resolvent = float(target @ np.linalg.solve(
        gram + WEIGHT_DECAY * np.eye(gram.shape[0]), target
    ))
    probabilities = count_array.astype(np.float64) / count_array.sum()
    entropy = float(-np.sum(probabilities * np.log(probabilities)))
    bit_ones = [
        int(sum(int(count_array[code]) * int(PATTERN_BITS[code, slot]) for code in range(8)))
        for slot in range(3)
    ]
    class_counts = {
        "y0_even_parity": int(sum(count_array[code] for code in range(8)
                                   if code.bit_count() % 2 == 0)),
        "y1_odd_parity": int(sum(count_array[code] for code in range(8)
                                  if code.bit_count() % 2 == 1)),
    }
    return {
        "counts_by_pattern_code_0_to_7": count_array.astype(int).tolist(),
        "count_multiset_ascending": sorted(count_array.astype(int).tolist()),
        "coverage": float(math.exp(entropy) / 8.0),
        "entropy_nats": entropy,
        "class_counts": class_counts,
        "support_bit_ones_by_original_input_bit": {
            str(input_bit): bit_ones[slot] for slot, input_bit in enumerate(SUPPORT)
        },
        "support_bit_signed_sum_by_original_input_bit": {
            str(input_bit): int(N_TRAIN - 2 * bit_ones[slot])
            for slot, input_bit in enumerate(SUPPORT)
        },
        "lambda_min_raw": float(eigenvalues[0]),
        "eigenvalues_ascending": eigenvalues.astype(float).tolist(),
        "target_eigenspaces": groups,
        "target_modal_tau_wd_0_01": tau_projector,
        "target_modal_tau_resolvent_check": tau_resolvent,
        "tau_projector_resolvent_abs_error": abs(tau_projector - tau_resolvent),
    }


def detect_history_onset(history: dict[str, Any]) -> tuple[int | None, int]:
    steps = history["eval_steps"]
    accuracies = history["test_acc"]
    for end in range(ONSET_WINDOW - 1, len(accuracies)):
        window = accuracies[end - ONSET_WINDOW + 1 : end + 1]
        if all(float(value) >= ONSET_THRESHOLD for value in window):
            return int(steps[end - ONSET_WINDOW + 1]), int(steps[-1])
    return None, int(steps[-1])


def history_audit(record: dict[str, Any]) -> dict[str, Any]:
    history = record["history"]
    steps = [int(value) for value in history["eval_steps"]]
    test_acc = history["test_acc"]
    aligned = bool(steps) and len(steps) == len(test_acc)
    for key in ("train_loss", "train_acc", "test_loss", "weight_norm"):
        aligned = aligned and len(history.get(key, [])) == len(steps)
    config = history.get("config", {})
    expected_onset, final_step = detect_history_onset(history)
    eval_every = int(config.get("eval_every", 0))
    expected_steps: list[int] = []
    if eval_every and final_step:
        expected_steps = [1]
        expected_steps.extend(range(eval_every, final_step + 1, eval_every))
        if expected_steps[-1] != final_step:
            expected_steps.append(final_step)
    event_expected = expected_onset is not None
    history_seed = config.get("seed")
    checks = {
        "history_array_lengths_aligned": aligned,
        "evaluation_steps_strictly_increasing": all(a < b for a, b in zip(steps, steps[1:])),
        "evaluation_cadence_matches_config": steps == expected_steps,
        "history_seed_matches_record": history_seed == int(record["seed"]),
        "device_cuda": config.get("device") == "cuda",
        "n_bits_matches": int(config.get("n_bits", -1)) == N_BITS,
        "support_matches": list(config.get("support", [])) == list(SUPPORT),
        "train_size_matches": int(history.get("train_size", -1)) == N_TRAIN,
        "test_size_matches": int(config.get("test_size", -1)) == N_TEST,
        "width_depth_match": (int(config.get("width", -1)), int(config.get("depth", -1))) == (256, 2),
        "optimizer_config_matches": (
            math.isclose(float(config.get("lr", math.nan)), 0.001, rel_tol=0, abs_tol=0)
            and math.isclose(float(config.get("weight_decay", math.nan)), WEIGHT_DECAY,
                             rel_tol=0, abs_tol=0)
            and int(config.get("batch_size", -1)) == 0
        ),
        "step_budget_matches": (
            int(record.get("budget", -1)) == BUDGET
            and int(config.get("steps", -1)) == BUDGET
        ),
        "event_matches_history": int(record.get("event", -1)) == int(event_expected),
        "onset_matches_history": record.get("onset") == expected_onset,
        "max_step_matches_history": int(record.get("max_step", -1)) == final_step,
        "best_test_acc_matches_history": bool(test_acc) and math.isclose(
            float(record.get("best_test_acc", math.nan)), max(map(float, test_acc)),
            rel_tol=0, abs_tol=1e-12,
        ),
    }
    if not event_expected:
        checks["administrative_censor_at_budget"] = (
            record.get("onset") is None and final_step == BUDGET
            and int(record.get("max_step", -1)) == BUDGET
        )
    else:
        checks["event_onset_precedes_or_equals_stop"] = (
            expected_onset is not None and expected_onset <= final_step <= BUDGET
        )
    return {
        "checks": checks,
        "final_step": final_step,
        "expected_onset": expected_onset,
        "event": int(record.get("event", -1)),
        "budget": int(record.get("budget", -1)),
        "config": config,
    }


def km_rmst(times: list[float], events: list[int], tau: float) -> float:
    """Kaplan-Meier restricted mean area on [0,tau] for event/censor rows."""
    if len(times) != len(events) or not times:
        raise ValueError("KM RMST requires aligned, nonempty times and event flags")
    if any(time < 0 or time > tau for time in times):
        raise ValueError("Observed times must lie inside the restricted interval")
    risk = len(times)
    survival = 1.0
    previous = 0.0
    area = 0.0
    observed_times = sorted({float(time) for time in times if time <= tau})
    for observed_time in observed_times:
        area += survival * (observed_time - previous)
        at_event = sum(1 for time, event in zip(times, events)
                       if event and float(time) == observed_time)
        censored_at_time = sum(1 for time, event in zip(times, events)
                               if not event and float(time) == observed_time)
        if risk <= 0 or at_event > risk:
            raise ArithmeticError("Invalid KM risk set")
        if at_event:
            survival *= 1.0 - at_event / risk
        risk -= at_event + censored_at_time
        previous = observed_time
    area += survival * (tau - previous)
    return float(area)


def pair_arm_outcomes(records: list[dict[str, Any]]) -> dict[str, Any]:
    events = [int(record["event"]) for record in records]
    times = [float(record["onset"]) if record["event"] else float(TAU)
             for record in records]
    event_rate = float(np.mean(events))
    arithmetic_rmst = float(np.mean(np.minimum(times, TAU)))
    km = km_rmst(times, events, TAU)
    return {
        "n_seeds": len(records),
        "events": int(sum(events)),
        "administratively_censored": int(len(events) - sum(events)),
        "event_rate": event_rate,
        "event_times_or_censor_times": times,
        "rmst_mean_min_time_tau": arithmetic_rmst,
        "rmst_kaplan_meier": km,
        "rmst_km_abs_error": abs(km - arithmetic_rmst),
    }


def exact_signflip_test(pair_differences: np.ndarray) -> dict[str, Any]:
    differences = np.asarray(pair_differences, dtype=np.float64)
    if differences.shape != (N_PAIRS,):
        raise ValueError(f"Expected {N_PAIRS} pair-level differences")
    bits = ((np.arange(1 << N_PAIRS, dtype=np.uint32)[:, None]
             >> np.arange(N_PAIRS, dtype=np.uint32)) & 1).astype(np.int8)
    signs = 2 * bits - 1
    null_statistics = (signs @ differences) / N_PAIRS
    observed = float(np.mean(differences))
    tolerance = 1e-14 * max(1.0, abs(observed))
    extreme = int(np.count_nonzero(np.abs(null_statistics) >= abs(observed) - tolerance))
    return {
        "observed_mean_pair_difference": observed,
        "two_sided_exact_p": extreme / float(1 << N_PAIRS),
        "extreme_sign_assignments": extreme,
        "total_sign_assignments": 1 << N_PAIRS,
        "null_assumption": "pair-level differences are sign-symmetric under the null",
    }


def crossed_pair_common_seed_bootstrap(
    differences: np.ndarray,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Resample pairs and one shared seed vector per replicate."""
    values = np.asarray(differences, dtype=np.float64)
    if values.shape != (N_PAIRS, len(N_SEEDS)):
        raise ValueError(f"Expected a {N_PAIRS}x{len(N_SEEDS)} pair-by-seed matrix")
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    batch_size = 512
    for start in range(0, replicates, batch_size):
        stop = min(start + batch_size, replicates)
        n = stop - start
        pair_ids = rng.integers(0, N_PAIRS, size=(n, N_PAIRS))
        # This seed vector is shared across all sampled pairs in each bootstrap replicate.
        seed_ids = rng.integers(0, len(N_SEEDS), size=(n, len(N_SEEDS)))
        sampled = values[pair_ids[:, :, None], seed_ids[:, None, :]]
        draws[start:stop] = np.mean(sampled, axis=(1, 2))
    low, high = np.quantile(draws, [0.025, 0.975], method="linear")
    return {
        "confidence_level": 0.95,
        "interval": [float(low), float(high)],
        "method": "crossed bootstrap: resample 16 pairs and an 8-seed vector; reuse the same sampled seed vector across every sampled pair in a replicate",
        "replicates": replicates,
        "rng_seed": seed,
    }


def holm_adjust_two(p_values: dict[str, float]) -> dict[str, float]:
    names = list(p_values)
    ordered = sorted(names, key=lambda name: p_values[name])
    adjusted: dict[str, float] = {}
    previous = 0.0
    for rank, name in enumerate(ordered):
        candidate = min(1.0, (len(names) - rank) * p_values[name])
        adjusted[name] = max(previous, candidate)
        previous = adjusted[name]
    return adjusted


def endpoint_summary(
    differences: np.ndarray,
    bootstrap_seed_offset: int,
) -> dict[str, Any]:
    values = np.asarray(differences, dtype=np.float64)
    pair_effects = np.mean(values, axis=1)
    return {
        "mean_fast_minus_slow": float(np.mean(pair_effects)),
        "standard_deviation_across_16_pair_effects": float(np.std(pair_effects, ddof=1)),
        "pair_effects_fast_minus_slow": pair_effects.astype(float).tolist(),
        "crossed_pair_common_seed_bootstrap_95_ci": crossed_pair_common_seed_bootstrap(
            values, seed=BOOTSTRAP_SEED + bootstrap_seed_offset
        ),
        "exact_2_to_16_two_sided_signflip": exact_signflip_test(pair_effects),
    }


def direction(value: float, expected: str, tolerance: float = 1e-12) -> str:
    if abs(value) <= tolerance:
        return "tie"
    aligned = value > 0 if expected == "positive" else value < 0
    return "aligned" if aligned else "reversed"


def outcome_alignment_categories(pair_rows: list[dict[str, Any]]) -> dict[str, Any]:
    event = Counter(row["event_rate_direction"] for row in pair_rows)
    rmst = Counter(row["rmst_direction"] for row in pair_rows)
    joint = Counter(row["joint_direction"] for row in pair_rows)
    return {
        "event_rate_pair_direction_counts": {key: event.get(key, 0) for key in ("aligned", "reversed", "tie")},
        "rmst_pair_direction_counts": {key: rmst.get(key, 0) for key in ("aligned", "reversed", "tie")},
        "joint_pair_direction_counts": {key: joint.get(key, 0) for key in ("aligned", "reversed", "tie", "mixed")},
        "pair_ids_by_event_rate_direction": {
            key: [row["pair_id"] for row in pair_rows if row["event_rate_direction"] == key]
            for key in ("aligned", "reversed", "tie")
        },
        "pair_ids_by_rmst_direction": {
            key: [row["pair_id"] for row in pair_rows if row["rmst_direction"] == key]
            for key in ("aligned", "reversed", "tie")
        },
        "pair_ids_by_joint_direction": {
            key: [row["pair_id"] for row in pair_rows if row["joint_direction"] == key]
            for key in ("aligned", "reversed", "tie", "mixed")
        },
    }


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def exact_config_check(manifest: dict[str, Any]) -> dict[str, bool]:
    expected = {
        "n_bits": 16,
        "support": [0, 3, 7],
        "train_size": 512,
        "test_size": 1024,
        "width": 256,
        "depth": 2,
        "steps": 15_000,
        "lr": 0.001,
        "weight_decay": 0.01,
        "eval_every": 100,
        "batch_size": 0,
    }
    config = manifest.get("training_config", {})
    return {
        key: config.get(key) == value
        for key, value in expected.items()
    }


def manifest_grid(manifest: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    groups = manifest.get("groups", [])
    by_cid: dict[int, dict[str, Any]] = {}
    by_pair: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    checks = {
        "frozen_before_training": manifest.get("status") == "frozen_before_training",
        "declares_16_pairs": manifest.get("n_pairs") == N_PAIRS,
        "seeds_are_0_through_7": manifest.get("init_seeds") == list(N_SEEDS),
        "32_unique_group_ids": len(groups) == N_GROUPS,
        "unique_cids": True,
        "exactly_16_unique_pair_ids": True,
        "exact_pair_arm_grid": True,
        "count_vectors_valid": True,
    }
    for group in groups:
        try:
            cid = int(group["cid"])
            pair_id = int(group["pair_id"])
            arm = str(group["arm"])
            counts = np.asarray(group["counts"], dtype=np.int64)
        except (KeyError, TypeError, ValueError):
            checks["count_vectors_valid"] = False
            continue
        if cid in by_cid:
            checks["unique_cids"] = False
        by_cid[cid] = group
        if arm in by_pair[pair_id]:
            checks["exact_pair_arm_grid"] = False
        by_pair[pair_id][arm] = group
        if counts.shape != (8,) or np.any(counts <= 0) or int(counts.sum()) != N_TRAIN:
            checks["count_vectors_valid"] = False
    if len(by_pair) != N_PAIRS:
        checks["exactly_16_unique_pair_ids"] = False
        checks["exact_pair_arm_grid"] = False
    for pair_id in by_pair:
        if set(by_pair[pair_id]) != {"fast_geometry", "slow_geometry"}:
            checks["exact_pair_arm_grid"] = False
    checks["all_checks_pass"] = all(checks.values())
    return by_cid, {"checks": checks, "group_count": len(groups), "pair_count": len(by_pair)}


def complete_grid(records: list[dict[str, Any]], group_by_cid: dict[int, dict[str, Any]]) -> dict[str, Any]:
    checks = {
        "exactly_256_records": len(records) == N_RUNS,
        "unique_cid_seed_grid": True,
        "all_cids_and_seeds_present_once": True,
        "record_key_matches_cid_seed": True,
        "record_group_fields_match_manifest": True,
        "seed_batches_are_eight_and_consistent": True,
        "batch_seconds_consistent_within_group": True,
        "peak_memory_consistent_within_group": True,
    }
    observed: set[tuple[int, int]] = set()
    records_by_group: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        try:
            cid, seed = int(record["cid"]), int(record["seed"])
        except (KeyError, TypeError, ValueError):
            checks["unique_cid_seed_grid"] = False
            continue
        key = (cid, seed)
        if key in observed:
            checks["unique_cid_seed_grid"] = False
        observed.add(key)
        records_by_group[cid].append(record)
        if record.get("key") != f"alignment_cid{cid}_seed{seed}":
            checks["record_key_matches_cid_seed"] = False
        source_group = group_by_cid.get(cid)
        if source_group is None:
            checks["record_group_fields_match_manifest"] = False
        else:
            for field, value in source_group.items():
                if record.get(field) != value:
                    checks["record_group_fields_match_manifest"] = False
    expected = {(cid, seed) for cid in group_by_cid for seed in N_SEEDS}
    checks["all_cids_and_seeds_present_once"] = observed == expected
    for cid in group_by_cid:
        group_records = records_by_group.get(cid, [])
        if sorted(int(row["seed"]) for row in group_records) != list(N_SEEDS):
            checks["all_cids_and_seeds_present_once"] = False
        if any(int(row.get("seed_batch_size", -1)) != 8 for row in group_records):
            checks["seed_batches_are_eight_and_consistent"] = False
        if len({row.get("seed_batch_size") for row in group_records}) != 1:
            checks["seed_batches_are_eight_and_consistent"] = False
        if len({row.get("batch_seconds") for row in group_records}) != 1:
            checks["batch_seconds_consistent_within_group"] = False
        if len({row.get("peak_allocated_mib") for row in group_records}) != 1:
            checks["peak_memory_consistent_within_group"] = False
    checks["all_checks_pass"] = all(checks.values())
    return {
        "checks": checks,
        "record_count": len(records),
        "unique_seed_rows": len(observed),
        "unique_batches": len(records_by_group),
        "runs_per_batch": {str(cid): len(rows) for cid, rows in sorted(records_by_group.items())},
    }


def current_source_hashes(training: dict[str, Any]) -> dict[str, Any]:
    recorded = training.get("source_sha256", {})
    checks: dict[str, bool] = {}
    rows = []
    for relative_path, expected in sorted(recorded.items()):
        path = ROOT / relative_path.replace("\\", "/")
        actual = file_sha256(path) if path.is_file() else None
        checks[relative_path] = actual == expected
        rows.append({"path": relative_path, "recorded_sha256": expected,
                     "current_sha256": actual, "matches": actual == expected})
    normalize = lambda value: str(value).replace("\\", "/")
    recorded_normalized = {normalize(key) for key in recorded}
    required = {
        "rebuttal/analysis/target_alignment_runner.py",
        "rebuttal/analysis/batched_training.py",
        "_parity_decisive_v2.py",
    }
    checks["required_runner_kernel_builder_hashes_present"] = required.issubset(recorded_normalized)
    return {"checks": checks, "all_recorded_hashes_match": all(checks.values()), "files": rows}


def executable_ast_without_docstrings(path: Path) -> str:
    class StripDocstrings(ast.NodeTransformer):
        def _visit_scope(self, node):
            self.generic_visit(node)
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                node.body = node.body[1:]
            return node

        def visit_Module(self, node):
            return self._visit_scope(node)

        def visit_ClassDef(self, node):
            return self._visit_scope(node)

        def visit_FunctionDef(self, node):
            return self._visit_scope(node)

        def visit_AsyncFunctionDef(self, node):
            return self._visit_scope(node)

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return ast.dump(StripDocstrings().visit(tree), annotate_fields=True, include_attributes=False)


def generator_source_provenance(manifest: dict[str, Any], manifest_sha: str) -> dict[str, Any]:
    """Reconcile the documented generator-only docstring hash divergence."""
    if not SOURCE_NOTE_PATH.is_file():
        return {
            "note_path": str(SOURCE_NOTE_PATH.relative_to(ROOT)),
            "checks": {"source_note_present": False},
            "all_checks_pass": False,
        }
    note = json.loads(SOURCE_NOTE_PATH.read_text(encoding="utf-8"))
    frozen_generator_path = ROOT / note["frozen_generator_archive"].replace("\\", "/")
    current_generator_path = ROOT / "rebuttal/analysis/design_target_alignment.py"
    manifest_source_hashes = manifest.get("source_sha256_before_training", {})
    frozen_generator_hash_in_manifest = manifest_source_hashes.get(
        "rebuttal\\analysis\\design_target_alignment.py",
        manifest_source_hashes.get("rebuttal/analysis/design_target_alignment.py"),
    )
    checks = {
        "source_note_present": True,
        "note_binds_frozen_manifest_sha": note.get("frozen_manifest_sha256") == manifest_sha,
        "manifest_source_sha_matches_note_frozen_generator_sha": (
            frozen_generator_hash_in_manifest == note.get("frozen_generator_sha256")
        ),
        "archived_frozen_generator_bytes_match_note_sha": (
            frozen_generator_path.is_file()
            and file_sha256(frozen_generator_path) == note.get("frozen_generator_sha256")
        ),
        "current_generator_sha_matches_note": (
            file_sha256(current_generator_path) == note.get("current_generator_sha256")
        ),
        "source_note_verified_original_bytes_and_ast": (
            note.get("original_bytes_reconstructed_and_hash_verified") is True
            and note.get("executable_ast_identical_after_stripping_docstrings") is True
        ),
        "current_executable_ast_matches_archived_frozen_generator": (
            frozen_generator_path.is_file()
            and executable_ast_without_docstrings(frozen_generator_path)
            == executable_ast_without_docstrings(current_generator_path)
        ),
        "source_note_states_scientific_design_unchanged": note.get("scientific_design_unchanged") is True,
        "source_note_states_no_selection_or_training_config_change": (
            note.get("selection_or_training_config_changed") is False
        ),
        "source_note_states_pilot_sha_unchanged": note.get("pilot_sha256_still_matches") is True,
        "source_note_states_runtime_sources_unchanged": note.get("runtime_source_sha256_unchanged") is True,
        "generator_sha_difference_is_explicit": (
            note.get("frozen_generator_sha256") != note.get("current_generator_sha256")
        ),
    }
    return {
        "note_path": str(SOURCE_NOTE_PATH.relative_to(ROOT)),
        "note_sha256": file_sha256(SOURCE_NOTE_PATH),
        "frozen_generator_archive": note.get("frozen_generator_archive"),
        "frozen_generator_archive_sha256": (
            file_sha256(frozen_generator_path) if frozen_generator_path.is_file() else None
        ),
        "frozen_generator_sha256": note.get("frozen_generator_sha256"),
        "current_generator_sha256": note.get("current_generator_sha256"),
        "manifest_generator_sha256": frozen_generator_hash_in_manifest,
        "change_description": note.get("change"),
        "operational_note": note.get("operational_note"),
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def root_geometry_acceptance_check(manifest: dict[str, Any], training: dict[str, Any]) -> dict[str, Any]:
    frozen = manifest.get("root_geometry_acceptance")
    executed = training.get("geometry_acceptance")
    checks = {
        "manifest_acceptance_present": isinstance(frozen, dict),
        "training_acceptance_present": isinstance(executed, dict),
    }
    if isinstance(frozen, dict) and isinstance(executed, dict):
        for key in ("n_pairs", "n_groups", "n_runs", "all_data_builders_checked",
                    "all_16_input_bit_margins_exactly_matched_each_pair_seed",
                    "closed_form_resolvent_matches_projector_calculation"):
            checks[f"{key}_matches"] = frozen.get(key) == executed.get(key)
        for key in ("max_eigenvalue_error", "max_coverage_error"):
            checks[f"{key}_matches"] = math.isclose(
                float(frozen.get(key, math.nan)), float(executed.get(key, math.nan)),
                rel_tol=0, abs_tol=1e-15,
            )
    checks["all_checks_pass"] = all(checks.values())
    return {"checks": checks, "manifest": frozen, "training": executed}


def audit_geometry(manifest_groups: dict[int, dict[str, Any]]) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    geometry_by_cid: dict[int, dict[str, Any]] = {}
    pair_rows = []
    checks = {
        "same_count_multiset_within_each_pair": True,
        "same_coverage_within_each_pair": True,
        "same_full_spectrum_within_each_pair": True,
        "same_raw_lambda_min_within_each_pair": True,
        "same_class_counts_within_each_pair": True,
        "same_support_bit_margins_within_each_pair": True,
        "tau_fast_less_than_tau_slow_each_pair": True,
        "projector_tau_matches_resolvent": True,
        "manifest_geometry_metadata_matches_recomputation": True,
    }
    by_pair: dict[int, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(dict)
    for cid, group in manifest_groups.items():
        geom = spectral_geometry(group["counts"])
        geometry_by_cid[cid] = geom
        by_pair[int(group["pair_id"])][str(group["arm"])] = (group, geom)
        if geom["tau_projector_resolvent_abs_error"] > 2e-10:
            checks["projector_tau_matches_resolvent"] = False
        saved_spectrum = np.asarray(group.get("eigenvalues_ascending", []), dtype=np.float64)
        saved_groups = group.get("eigenspace_groups", [])
        group_match = (
            math.isclose(float(group.get("coverage", math.nan)), geom["coverage"],
                         rel_tol=0, abs_tol=GEOMETRY_TOL)
            and math.isclose(float(group.get("lambda_min_raw", math.nan)), geom["lambda_min_raw"],
                             rel_tol=0, abs_tol=GEOMETRY_TOL)
            and math.isclose(float(group.get("target_tau", math.nan)), geom["target_modal_tau_wd_0_01"],
                             rel_tol=0, abs_tol=2e-10)
            and math.isclose(float(group.get("target_min_mass", math.nan)),
                             geom["target_eigenspaces"][0]["q_projector_mass"],
                             rel_tol=0, abs_tol=2e-10)
            and saved_spectrum.shape == (7,)
            and float(np.max(np.abs(saved_spectrum - geom["eigenvalues_ascending"]))) <= GEOMETRY_TOL
            and len(saved_groups) == len(geom["target_eigenspaces"])
            and list(group.get("label_counts_y0_y1", [])) == [
                geom["class_counts"]["y0_even_parity"],
                geom["class_counts"]["y1_odd_parity"],
            ]
        )
        if group_match:
            for saved, computed in zip(saved_groups, geom["target_eigenspaces"]):
                group_match = group_match and (
                    int(saved.get("multiplicity", -1)) == computed["multiplicity"]
                    and math.isclose(float(saved.get("eigenvalue", math.nan)),
                                     computed["eigenvalue_mean"], rel_tol=0, abs_tol=GEOMETRY_TOL)
                    and math.isclose(float(saved.get("eigenvalue_min", math.nan)),
                                     computed["eigenvalue_min"], rel_tol=0, abs_tol=GEOMETRY_TOL)
                    and math.isclose(float(saved.get("eigenvalue_max", math.nan)),
                                     computed["eigenvalue_max"], rel_tol=0, abs_tol=GEOMETRY_TOL)
                    and math.isclose(float(saved.get("target_mass", math.nan)),
                                     computed["q_projector_mass"], rel_tol=0, abs_tol=2e-10)
                )
        checks["manifest_geometry_metadata_matches_recomputation"] &= group_match
    for pair_id in sorted(by_pair):
        arms = by_pair[pair_id]
        if set(arms) != {"fast_geometry", "slow_geometry"}:
            continue
        fast_group, fast = arms["fast_geometry"]
        slow_group, slow = arms["slow_geometry"]
        multiset_equal = fast["count_multiset_ascending"] == slow["count_multiset_ascending"]
        coverage_error = abs(fast["coverage"] - slow["coverage"])
        spectrum_error = float(np.max(np.abs(
            np.asarray(fast["eigenvalues_ascending"])
            - np.asarray(slow["eigenvalues_ascending"])
        )))
        lambda_error = abs(fast["lambda_min_raw"] - slow["lambda_min_raw"])
        class_equal = fast["class_counts"] == slow["class_counts"]
        support_equal = (
            fast["support_bit_ones_by_original_input_bit"]
            == slow["support_bit_ones_by_original_input_bit"]
        )
        tau_direction = fast["target_modal_tau_wd_0_01"] < slow["target_modal_tau_wd_0_01"]
        checks["same_count_multiset_within_each_pair"] &= multiset_equal
        checks["same_coverage_within_each_pair"] &= coverage_error <= GEOMETRY_TOL
        checks["same_full_spectrum_within_each_pair"] &= spectrum_error <= GEOMETRY_TOL
        checks["same_raw_lambda_min_within_each_pair"] &= lambda_error <= GEOMETRY_TOL
        checks["same_class_counts_within_each_pair"] &= class_equal
        checks["same_support_bit_margins_within_each_pair"] &= support_equal
        checks["tau_fast_less_than_tau_slow_each_pair"] &= tau_direction
        pair_rows.append({
            "pair_id": pair_id,
            "fast_cid": int(fast_group["cid"]),
            "slow_cid": int(slow_group["cid"]),
            "count_multiset_ascending": fast["count_multiset_ascending"],
            "count_multiset_equal": multiset_equal,
            "coverage_fast": fast["coverage"],
            "coverage_slow": slow["coverage"],
            "coverage_abs_difference": coverage_error,
            "lambda_min_raw_fast": fast["lambda_min_raw"],
            "lambda_min_raw_slow": slow["lambda_min_raw"],
            "lambda_min_raw_abs_difference": lambda_error,
            "eigenvalues_fast_ascending": fast["eigenvalues_ascending"],
            "eigenvalues_slow_ascending": slow["eigenvalues_ascending"],
            "full_spectrum_max_abs_difference": spectrum_error,
            "class_counts_fast": fast["class_counts"],
            "class_counts_slow": slow["class_counts"],
            "support_bit_ones_fast_by_input_bit": fast["support_bit_ones_by_original_input_bit"],
            "support_bit_ones_slow_by_input_bit": slow["support_bit_ones_by_original_input_bit"],
            "target_eigenspaces_fast": fast["target_eigenspaces"],
            "target_eigenspaces_slow": slow["target_eigenspaces"],
            "target_tau_fast": fast["target_modal_tau_wd_0_01"],
            "target_tau_slow": slow["target_modal_tau_wd_0_01"],
            "target_tau_slow_minus_fast": (
                slow["target_modal_tau_wd_0_01"] - fast["target_modal_tau_wd_0_01"]
            ),
            "target_tau_slow_over_fast": (
                slow["target_modal_tau_wd_0_01"] / fast["target_modal_tau_wd_0_01"]
            ),
            "tau_fast_less_than_tau_slow": tau_direction,
        })
    checks["all_checks_pass"] = all(checks.values())
    return geometry_by_cid, pair_rows, checks


def group_data_builder() -> tuple[Any, Any, Any, Any]:
    # Imported only after the full training grid is confirmed.
    from _parity_decisive_v2 import build_from_counts
    from rebuttal.analysis.label_audit_gf2 import solve_affine_parity_from_xy
    from src.parity_composition import make_test_set
    return build_from_counts, solve_affine_parity_from_xy, make_test_set, np


def audit_training_xy(
    records: list[dict[str, Any]],
    manifest_groups: dict[int, dict[str, Any]],
    training: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    build_from_counts, solve_affine_parity_from_xy, make_test_set, _ = group_data_builder()
    cfg = training["training_engine"]
    if cfg != "batched":
        raise ValueError(f"Expected the frozen batched training engine; found {cfg!r}")
    run_by_key = {(int(row["cid"]), int(row["seed"])): row for row in records}
    run_audits = []
    feature_marginals: dict[tuple[int, int], list[int]] = {}
    checks = {
        "all_train_input_hashes_match_rebuilt_builder_data": True,
        "all_train_label_hashes_match_rebuilt_builder_data": True,
        "all_per_record_input_bit_ones_match_builder": True,
        "all_per_record_class_conditional_input_bit_ones_match_builder": True,
        "all_gf2_systems_rank_17_unique_and_consistent": True,
        "all_gf2_solutions_recover_true_support_posthoc": True,
        "all_gf2_solutions_have_zero_intercept_posthoc": True,
        "all_gf2_training_predictions_exact": True,
        "all_rebuilt_support_pattern_counts_match_manifest": True,
        "all_16_input_bit_marginals_match_within_pair_seed": True,
        "all_builder_rows_have_512_examples_and_16_bits": True,
    }
    for cid, group in sorted(manifest_groups.items()):
        counts = np.asarray(group["counts"], dtype=np.int64)
        pair_id = int(group["pair_id"])
        arm = str(group["arm"])
        for seed in N_SEEDS:
            record = run_by_key[(cid, seed)]
            inputs, labels = build_from_counts(counts, N_BITS, SUPPORT, seed)
            inputs = np.asarray(inputs)
            labels = np.asarray(labels).reshape(-1)
            input_hash = array_sha256(inputs)
            label_hash = array_sha256(labels)
            input_hash_match = input_hash == record.get("train_input_sha256")
            label_hash_match = label_hash == record.get("train_label_sha256")
            checks["all_train_input_hashes_match_rebuilt_builder_data"] &= input_hash_match
            checks["all_train_label_hashes_match_rebuilt_builder_data"] &= label_hash_match
            checks["all_builder_rows_have_512_examples_and_16_bits"] &= inputs.shape == (N_TRAIN, N_BITS)
            observed_pattern_counts = np.bincount(
                inputs[:, list(SUPPORT)] @ (1 << np.arange(3)), minlength=8
            )
            pattern_counts_match = bool(np.array_equal(observed_pattern_counts, counts))
            checks["all_rebuilt_support_pattern_counts_match_manifest"] &= pattern_counts_match
            input_ones = inputs.sum(axis=0).astype(int).tolist()
            feature_marginals[(cid, seed)] = input_ones
            conditional_ones = [
                inputs[labels == label].sum(axis=0).astype(int).tolist()
                for label in (0, 1)
            ]
            input_marginal_match = record.get("input_bit_ones") == input_ones
            conditional_marginal_match = (
                record.get("class_conditional_input_bit_ones_y0_y1") == conditional_ones
            )
            checks["all_per_record_input_bit_ones_match_builder"] &= input_marginal_match
            checks["all_per_record_class_conditional_input_bit_ones_match_builder"] &= conditional_marginal_match

            # X,y are the solver's only input. The true support is inspected after it returns.
            solution = solve_affine_parity_from_xy(inputs, labels)
            recovered = [index for index, weight in enumerate(solution["solution_weights"] or [])
                         if int(weight) != 0]
            recovered_ok = recovered == list(SUPPORT)
            intercept_ok = solution["solution_intercept"] == 0
            rank_ok = (
                solution["coefficient_design_rank_gf2"] == N_BITS + 1
                and solution["system_consistent"]
                and solution["unique_solution"]
            )
            exact_fit = solution["training_accuracy"] == 1.0
            checks["all_gf2_systems_rank_17_unique_and_consistent"] &= rank_ok
            checks["all_gf2_solutions_recover_true_support_posthoc"] &= recovered_ok
            checks["all_gf2_solutions_have_zero_intercept_posthoc"] &= intercept_ok
            checks["all_gf2_training_predictions_exact"] &= exact_fit
            run_audits.append({
                "cid": cid,
                "pair_id": pair_id,
                "arm": arm,
                "seed": seed,
                "rebuilt_train_input_sha256": input_hash,
                "record_train_input_sha256": record.get("train_input_sha256"),
                "train_input_hash_match": input_hash_match,
                "rebuilt_train_label_sha256": label_hash,
                "record_train_label_sha256": record.get("train_label_sha256"),
                "train_label_hash_match": label_hash_match,
                "input_one_counts_by_bit_0_to_15": input_ones,
                "input_signed_sums_by_bit_0_to_15": [N_TRAIN - 2 * value for value in input_ones],
                "class_conditional_input_bit_ones_y0_y1": conditional_ones,
                "recorded_input_bit_ones_match": input_marginal_match,
                "recorded_class_conditional_input_bit_ones_match": conditional_marginal_match,
                "support_pattern_counts_match": pattern_counts_match,
                "gf2_rank": int(solution["coefficient_design_rank_gf2"]),
                "gf2_consistent": bool(solution["system_consistent"]),
                "gf2_unique_solution": bool(solution["unique_solution"]),
                "gf2_recovered_support_posthoc": recovered,
                "gf2_support_matches_posthoc": recovered_ok,
                "gf2_intercept_posthoc": solution["solution_intercept"],
                "gf2_intercept_matches_posthoc": intercept_ok,
                "gf2_training_accuracy": solution["training_accuracy"],
                "event": int(record["event"]),
                "onset": record["onset"],
                "max_step": int(record["max_step"]),
                "budget": int(record["budget"]),
                "rmst_time_or_censor": float(record["onset"] if record["event"] else TAU),
                "batch_seconds": float(record["batch_seconds"]),
                "peak_allocated_mib": float(record["peak_allocated_mib"]),
            })

    pair_lookup: dict[int, dict[str, int]] = defaultdict(dict)
    for cid, group in manifest_groups.items():
        pair_lookup[int(group["pair_id"])][str(group["arm"])] = cid
    for pair_id, arms in pair_lookup.items():
        if set(arms) != {"fast_geometry", "slow_geometry"}:
            checks["all_16_input_bit_marginals_match_within_pair_seed"] = False
            continue
        for seed in N_SEEDS:
            fast = feature_marginals[(arms["fast_geometry"], seed)]
            slow = feature_marginals[(arms["slow_geometry"], seed)]
            if fast != slow:
                checks["all_16_input_bit_marginals_match_within_pair_seed"] = False

    cfg = training.get("geometry_acceptance", {})
    checks["runner_geometry_acceptance_present"] = bool(cfg)
    if cfg:
        checks["runner_geometry_acceptance_grid_matches"] = (
            cfg.get("n_pairs") == N_PAIRS
            and cfg.get("n_groups") == N_GROUPS
            and cfg.get("n_runs") == N_RUNS
        )
        for key in (
            "all_data_builders_checked",
            "all_16_input_bit_margins_exactly_matched_each_pair_seed",
            "closed_form_resolvent_matches_projector_calculation",
        ):
            if key in cfg:
                checks[f"runner_geometry_{key}"] = bool(cfg[key])

    return run_audits, {
        "checks": checks,
        "training_run_count": len(run_audits),
        "gf2_rank_counts": dict(Counter(row["gf2_rank"] for row in run_audits)),
    }


def compute_test_hashes(manifest: dict[str, Any], training: dict[str, Any]) -> dict[str, Any]:
    from src.parity_composition import make_test_set
    cfg = dict(manifest["training_config"])
    test = make_test_set(cfg["n_bits"], tuple(cfg["support"]), cfg["test_size"], manifest["test_seed"])
    input_hash = array_sha256(test.inputs)
    label_hash = array_sha256(test.labels)
    return {
        "test_seed": int(manifest["test_seed"]),
        "input_sha256_recomputed": input_hash,
        "input_sha256_recorded": training.get("test_input_sha256"),
        "input_sha256_matches": input_hash == training.get("test_input_sha256"),
        "label_sha256_recomputed": label_hash,
        "label_sha256_recorded": training.get("test_label_sha256"),
        "label_sha256_matches": label_hash == training.get("test_label_sha256"),
    }


def classify_pair_directions(row: dict[str, Any]) -> None:
    row["event_rate_direction"] = direction(row["event_rate_fast_minus_slow"], "positive")
    row["rmst_direction"] = direction(row["rmst_fast_minus_slow"], "negative")
    directions = (row["event_rate_direction"], row["rmst_direction"])
    if "tie" in directions:
        row["joint_direction"] = "tie"
    elif directions == ("aligned", "aligned"):
        row["joint_direction"] = "aligned"
    elif directions == ("reversed", "reversed"):
        row["joint_direction"] = "reversed"
    else:
        row["joint_direction"] = "mixed"


def aggregate_outcomes(
    records: list[dict[str, Any]],
    manifest_groups: dict[int, dict[str, Any]],
    pair_geometry_rows: list[dict[str, Any]],
    history_by_key: dict[tuple[int, int], dict[str, Any]],
    geometry_by_cid: dict[int, dict[str, Any]],
    xy_run_audits: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records_by_pair_arm: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        group = manifest_groups[int(row["cid"])]
        records_by_pair_arm[int(group["pair_id"])][str(group["arm"])].append(row)
    xy_by_key = {(row["cid"], row["seed"]): row for row in xy_run_audits}
    geometry_by_pair = {row["pair_id"]: row for row in pair_geometry_rows}

    event_differences = np.zeros((N_PAIRS, len(N_SEEDS)), dtype=np.float64)
    rmst_differences = np.zeros_like(event_differences)
    pair_rows = []
    pair_ids = sorted({int(row["pair_id"]) for row in pair_geometry_rows})
    if len(pair_ids) != N_PAIRS:
        raise ValueError(f"Expected {N_PAIRS} unique pair IDs; found {len(pair_ids)}")
    for pair_index, pair_id in enumerate(pair_ids):
        arms = records_by_pair_arm[pair_id]
        fast_records = sorted(arms["fast_geometry"], key=lambda row: int(row["seed"]))
        slow_records = sorted(arms["slow_geometry"], key=lambda row: int(row["seed"]))
        fast = pair_arm_outcomes(fast_records)
        slow = pair_arm_outcomes(slow_records)
        for seed_index, seed in enumerate(N_SEEDS):
            f = next(row for row in fast_records if int(row["seed"]) == seed)
            s = next(row for row in slow_records if int(row["seed"]) == seed)
            event_differences[pair_index, seed_index] = int(f["event"]) - int(s["event"])
            f_time = float(f["onset"]) if f["event"] else float(TAU)
            s_time = float(s["onset"]) if s["event"] else float(TAU)
            rmst_differences[pair_index, seed_index] = f_time - s_time
        pair_geom = geometry_by_pair[pair_id]
        run_margins = []
        for seed in N_SEEDS:
            fast_cid = int(pair_geom["fast_cid"])
            slow_cid = int(pair_geom["slow_cid"])
            fm = xy_by_key[(fast_cid, seed)]["input_one_counts_by_bit_0_to_15"]
            sm = xy_by_key[(slow_cid, seed)]["input_one_counts_by_bit_0_to_15"]
            fcc = xy_by_key[(fast_cid, seed)]["class_conditional_input_bit_ones_y0_y1"]
            scc = xy_by_key[(slow_cid, seed)]["class_conditional_input_bit_ones_y0_y1"]
            run_margins.append({
                "seed": seed,
                "fast_input_bit_ones_0_to_15": fm,
                "slow_input_bit_ones_0_to_15": sm,
                "difference_slow_minus_fast_0_to_15": [b - a for a, b in zip(fm, sm)],
                "fast_class_conditional_input_bit_ones_y0_y1": fcc,
                "slow_class_conditional_input_bit_ones_y0_y1": scc,
                "class_conditional_difference_slow_minus_fast_y0_y1": [
                    [b - a for a, b in zip(fast_class, slow_class)]
                    for fast_class, slow_class in zip(fcc, scc)
                ],
            })
        row = {
            **pair_geom,
            "n_seeds_each_arm": 8,
            "fast_outcomes": fast,
            "slow_outcomes": slow,
            "event_rate_fast_minus_slow": fast["event_rate"] - slow["event_rate"],
            "rmst_fast_minus_slow": fast["rmst_kaplan_meier"] - slow["rmst_kaplan_meier"],
            "paired_seed_event_differences_fast_minus_slow": event_differences[pair_index].astype(int).tolist(),
            "paired_seed_rmst_differences_fast_minus_slow": rmst_differences[pair_index].tolist(),
            "event_rate_rmst_input_margins_by_seed": run_margins,
            "max_abs_pair_class_conditional_input_marginal_difference": max(
                abs(value)
                for seed_row in run_margins
                for label_row in seed_row["class_conditional_difference_slow_minus_fast_y0_y1"]
                for value in label_row
            ),
            "rmst_is_equal_to_mean_min_time_tau": (
                fast["rmst_km_abs_error"] <= 1e-9 and slow["rmst_km_abs_error"] <= 1e-9
            ),
        }
        classify_pair_directions(row)
        pair_rows.append(row)

    event_primary = endpoint_summary(event_differences, 0)
    rmst_primary = endpoint_summary(rmst_differences, 1)
    p_values = {
        "event_rate": event_primary["exact_2_to_16_two_sided_signflip"]["two_sided_exact_p"],
        "rmst": rmst_primary["exact_2_to_16_two_sided_signflip"]["two_sided_exact_p"],
    }
    adjusted = holm_adjust_two(p_values)
    for name, item in (("event_rate", event_primary), ("rmst", rmst_primary)):
        item["holm_adjusted_p_across_two_co_primaries"] = adjusted[name]
        item["holm_significant_at_0_05"] = adjusted[name] < 0.05
    summary = {
        "independent_pair_count": N_PAIRS,
        "nested_seed_count_per_pair_per_arm": len(N_SEEDS),
        "co_primary_endpoints": {
            "event_rate_fast_minus_slow": event_primary,
            "rmst_15000_fast_minus_slow_steps": rmst_primary,
        },
        "holm_familywise_alpha": 0.05,
        "directional_expectation": {
            "event_rate_fast_minus_slow": "positive",
            "rmst_fast_minus_slow": "negative",
        },
        "pair_direction_counts_and_ids": outcome_alignment_categories(pair_rows),
        "rmst_km_check_all_pairs": all(row["rmst_is_equal_to_mean_min_time_tau"] for row in pair_rows),
        "raw_lambda_estimand_note": (
            "Raw lambda_min and the full spectrum are matched within each pair. They can vary across pairs, "
            "so this contrast tests target-aware refinement conditional on pair-level spectral geometry; "
            "it is not an isolated causal test of raw lambda_min."
        ),
    }
    conditional_differences = [
        seed_row["class_conditional_difference_slow_minus_fast_y0_y1"]
        for pair_row in pair_rows
        for seed_row in pair_row["event_rate_rmst_input_margins_by_seed"]
    ]
    summary["class_conditional_input_marginal_audit"] = {
        "global_16_input_bit_marginals_match_within_each_pair_seed": True,
        "max_abs_class_conditional_input_bit_difference_by_y0_y1": {
            f"y{label}": [
                max(abs(row[label][bit]) for row in conditional_differences)
                for bit in range(N_BITS)
            ]
            for label in range(2)
        },
        "max_abs_class_conditional_input_bit_difference_overall": max(
            abs(value)
            for row in conditional_differences
            for label_row in row
            for value in label_row
        ),
        "note": "Global feature-bit marginals are a frozen matched constraint. Label-conditional input-bit marginals are reported descriptively and were not a matching constraint.",
    }
    return pair_rows, summary


def make_run_rows(
    records: list[dict[str, Any]],
    history_audits: dict[tuple[int, int], dict[str, Any]],
    xy_run_audits: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    xy = {(row["cid"], row["seed"]): row for row in xy_run_audits}
    rows = []
    for record in sorted(records, key=lambda row: (int(row["pair_id"]), int(row["seed"]), str(row["arm"]))):
        cid, seed = int(record["cid"]), int(record["seed"])
        check = history_audits[(cid, seed)]
        rebuilt = xy[(cid, seed)]
        rows.append({
            "cid": cid,
            "pair_id": int(record["pair_id"]),
            "arm": str(record["arm"]),
            "seed": seed,
            "event": int(record["event"]),
            "onset": record["onset"],
            "max_step": int(record["max_step"]),
            "budget": int(record["budget"]),
            "rmst_time_or_censor": rebuilt["rmst_time_or_censor"],
            "batch_seconds": float(record["batch_seconds"]),
            "seed_batch_size": int(record["seed_batch_size"]),
            "peak_allocated_mib": float(record["peak_allocated_mib"]),
            "train_input_sha256": record.get("train_input_sha256"),
            "train_input_hash_match": rebuilt["train_input_hash_match"],
            "train_label_sha256": record.get("train_label_sha256"),
            "train_label_hash_match": rebuilt["train_label_hash_match"],
            "input_bit_ones_0_to_15": rebuilt["input_one_counts_by_bit_0_to_15"],
            "gf2_rank": rebuilt["gf2_rank"],
            "gf2_unique_solution": rebuilt["gf2_unique_solution"],
            "gf2_recovered_support_posthoc": rebuilt["gf2_recovered_support_posthoc"],
            "gf2_intercept_posthoc": rebuilt["gf2_intercept_posthoc"],
            "gf2_training_accuracy": rebuilt["gf2_training_accuracy"],
            "history_checks_pass": all(check["checks"].values()),
        })
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                             if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})


def write_plot(outdir: Path, pair_rows: list[dict[str, Any]], inference: dict[str, Any]) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    x = [row["pair_id"] for row in pair_rows]
    event_effects = [row["event_rate_fast_minus_slow"] for row in pair_rows]
    rmst_effects = [row["rmst_fast_minus_slow"] / 1000.0 for row in pair_rows]
    event_mean = inference["co_primary_endpoints"]["event_rate_fast_minus_slow"]["mean_fast_minus_slow"]
    rmst_mean = inference["co_primary_endpoints"]["rmst_15000_fast_minus_slow_steps"]["mean_fast_minus_slow"] / 1000.0
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    for ax, values, mean, ylabel, title in (
        (axes[0], event_effects, event_mean, "Fast − slow event-rate difference", "Event rate"),
        (axes[1], rmst_effects, rmst_mean, "Fast − slow RMST difference (×1,000 steps)", "RMST through 15,000 steps"),
    ):
        ax.axhline(0, color="#667085", linewidth=1, linestyle="--")
        ax.axhline(mean, color="#b42318", linewidth=1.4, label=f"Mean = {mean:.3f}")
        ax.scatter(x, values, color="#155eef", s=34, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("Independent matched pair")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.grid(axis="y", color="#eaecf0", linewidth=0.8)
        ax.legend(frameon=False, loc="best")
    png = outdir / "target_alignment_analysis.png"
    svg = outdir / "target_alignment_analysis.svg"
    fig.savefig(png, dpi=180)
    fig.savefig(svg)
    plt.close(fig)
    return [png.name, svg.name]


def markdown_report(analysis: dict[str, Any]) -> str:
    inf = analysis["outcomes"]
    event = inf["co_primary_endpoints"]["event_rate_fast_minus_slow"]
    rmst = inf["co_primary_endpoints"]["rmst_15000_fast_minus_slow_steps"]
    lines = [
        "# E5 target-alignment analysis",
        "",
        f"Generated {analysis['analysis_utc']} UTC from the complete frozen 256-run result.",
        "",
        "## Main paired estimates",
        "",
        "- The independent unit is the matched count multiset pair (16 pairs); the eight initializations are nested repeats.",
        f"- Event-rate difference, fast minus slow: **{event['mean_fast_minus_slow']:+.3f}**; crossed pair × common-seed bootstrap 95% CI {event['crossed_pair_common_seed_bootstrap_95_ci']['interval']}; exact two-sided sign-flip p={event['exact_2_to_16_two_sided_signflip']['two_sided_exact_p']:.5f}; Holm p={event['holm_adjusted_p_across_two_co_primaries']:.5f}.",
        f"- RMST difference through 15,000 steps, fast minus slow: **{rmst['mean_fast_minus_slow']:+.1f} steps**; crossed pair × common-seed bootstrap 95% CI {rmst['crossed_pair_common_seed_bootstrap_95_ci']['interval']}; exact two-sided sign-flip p={rmst['exact_2_to_16_two_sided_signflip']['two_sided_exact_p']:.5f}; Holm p={rmst['holm_adjusted_p_across_two_co_primaries']:.5f}.",
        "- The sign-flip test uses all 2^16 pair sign assignments and assumes sign symmetry of pair-level differences under the null. Holm adjustment covers the two co-primary endpoints.",
        "- RMST was independently calculated as both the KM area and mean min(event onset, 15,000); the two agree for every pair arm under administrative censoring.",
        "",
        "## Pair-by-pair outcomes",
        "",
        "Direction is aligned when fast geometry has a higher event rate and lower RMST; ties are kept explicit.",
        "",
        "| Pair | Fast events / 8 | Slow events / 8 | Event-rate Δ | Fast RMST | Slow RMST | RMST Δ | Event direction | RMST direction | Joint | λmin fast = slow | τ fast → slow |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|---:|",
    ]
    for row in analysis["pairs"]:
        lines.append(
            f"| {row['pair_id']} | {row['fast_outcomes']['events']}/8 | {row['slow_outcomes']['events']}/8 | "
            f"{row['event_rate_fast_minus_slow']:+.3f} | {row['fast_outcomes']['rmst_kaplan_meier']:.1f} | "
            f"{row['slow_outcomes']['rmst_kaplan_meier']:.1f} | {row['rmst_fast_minus_slow']:+.1f} | "
            f"{row['event_rate_direction']} | {row['rmst_direction']} | {row['joint_direction']} | "
            f"{row['lambda_min_raw_fast']:.6f} | {row['target_tau_fast']:.3f} → {row['target_tau_slow']:.3f} |"
        )
    counts = inf["pair_direction_counts_and_ids"]
    lines.extend([
        "",
        "Direction counts (all 16 pairs retained):",
        "",
        f"- Event rate: {counts['event_rate_pair_direction_counts']}; pair IDs {counts['pair_ids_by_event_rate_direction']}.",
        f"- RMST: {counts['rmst_pair_direction_counts']}; pair IDs {counts['pair_ids_by_rmst_direction']}.",
        f"- Joint: {counts['joint_pair_direction_counts']}; pair IDs {counts['pair_ids_by_joint_direction']}.",
        "",
        "## Design and integrity checks",
        "",
        f"- Full count multiset, coverage, raw λmin, complete seven-eigenvalue spectrum, class counts, and three support-bit margins match within every pair: **{analysis['geometry_checks']['all_checks_pass']}**.",
        f"- Rebuilt training input/label hashes match all saved run hashes: **{analysis['training_data_checks']['checks']['all_train_input_hashes_match_rebuilt_builder_data']} / {analysis['training_data_checks']['checks']['all_train_label_hashes_match_rebuilt_builder_data']}**.",
        f"- Saved per-run all-bit and class-conditional bit counts match rebuilt arrays: **{analysis['training_data_checks']['checks']['all_per_record_input_bit_ones_match_builder']} / {analysis['training_data_checks']['checks']['all_per_record_class_conditional_input_bit_ones_match_builder']}**. Global 16-bit margins are matched within every pair-seed; label-conditional differences are descriptive.",
        f"- GF(2) training-only affine recovery is rank 17, unique, exact, and recovers support [0,3,7] post hoc for all {analysis['training_data_checks']['training_run_count']} seed datasets: **{analysis['training_data_checks']['checks']['all_gf2_systems_rank_17_unique_and_consistent']} / {analysis['training_data_checks']['checks']['all_gf2_solutions_recover_true_support_posthoc']}**.",
        f"- Timed training calls: {analysis['runtime']['individual_seed_runs']} run records, {analysis['runtime']['unique_eight_seed_batches']} unique eight-seed batches; deduplicated `batch_seconds` sum {analysis['runtime']['deduplicated_training_call_seconds']:.3f} seconds. This is trainer-call wall time, not GPU-utilization hours.",
        f"- Generator-source provenance: frozen SHA `{analysis['generator_source_provenance']['frozen_generator_sha256']}` differs from current SHA `{analysis['generator_source_provenance']['current_generator_sha256']}`. The archived source hash and executable AST after stripping docstrings match; the note records no design/configuration change: [{Path(analysis['generator_source_provenance']['note_path']).name}](target_alignment_source_note.json).",
        "- Raw λmin varies across matched pairs but is held fixed within each pair. The contrast tests target-aware refinement conditional on the matched spectrum; it does not isolate a causal effect of raw λmin or identify target projector mass as the only changing factor.",
        "- The assignment changes degree-two pattern structure. Matching global input-bit marginals does not fix label-conditional nuisance correlations or establish that the trained MLP follows the fixed-feature modal trajectory.",
        "",
        "Full per-seed histories and geometry remain in the source results. See `target_alignment_analysis.json`, `_pairs.csv`, and `_runs.csv` for complete machine-readable tables.",
        "",
    ])
    return "\n".join(lines)


def progress_only(manifest: dict[str, Any], training: dict[str, Any], manifest_path: Path,
                  outdir: Path, reason: str) -> Path:
    """Write metadata only; deliberately do not inspect partial run records."""
    payload = {
        "analysis_status": "pending" if training.get("status") != "complete" else "metadata_only_complete",
        "reason": reason,
        "manifest_path": str(manifest_path),
        "manifest_status": manifest.get("status"),
        "manifest_sha256": file_sha256(manifest_path),
        "training_status": training.get("status"),
        "planned_runs": training.get("planned_runs"),
        "completed_runs": training.get("completed_runs"),
        "updated_utc": training.get("updated_utc"),
        "training_manifest_sha256_matches": (
            training.get("manifest_sha256") == file_sha256(manifest_path)
            if training.get("manifest_sha256") else None
        ),
        "scientific_outcomes_inspected": False,
    }
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "target_alignment_analysis_progress.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def metadata_progress(manifest_path: Path, training_path: Path, outdir: Path) -> Path:
    """Read status metadata only; never access the training records array."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen E5 manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if training_path.is_file():
        training = json.loads(training_path.read_text(encoding="utf-8"))
    else:
        training = {"status": "not_started", "planned_runs": None, "completed_runs": 0}
    return progress_only(
        manifest, training, manifest_path, outdir,
        "explicit metadata-only progress check; outcome records were not inspected",
    )


def self_check() -> dict[str, Any]:
    """Small numerical checks for degeneracy, exact sign flips and KM RMST."""
    rng = np.random.default_rng(173)
    raw = rng.normal(size=(7, 7))
    orthogonal, _ = np.linalg.qr(raw)
    eigenvalues = np.asarray([0.2, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    gram = orthogonal @ np.diag(eigenvalues) @ orthogonal.T
    target = rng.normal(size=7)
    target /= np.linalg.norm(target)
    target_col = 0
    first = np.linalg.eigh(gram)
    groups = eigenspace_projector_masses(first[0], first[1], target_col)
    tau_grouped = float(sum(row["q_projector_mass"] / (row["eigenvalue_mean"] + WEIGHT_DECAY)
                            for row in groups))
    target_basis = np.eye(7)[:, target_col]
    tau_direct = float(target_basis @ np.linalg.solve(
        gram + WEIGHT_DECAY * np.eye(7), target_basis
    ))
    # Rotate the arbitrary eigenbasis inside the repeated two-dimensional subspace.
    angle = 0.71
    rotation = np.eye(7)
    rotation[:2, :2] = [[math.cos(angle), -math.sin(angle)],
                        [math.sin(angle), math.cos(angle)]]
    rotated_vectors = first[1] @ rotation
    rotated_groups = eigenspace_projector_masses(first[0], rotated_vectors, target_col)
    repeated = next(row for row in groups if row["multiplicity"] == 2)
    repeated_rotated = next(row for row in rotated_groups if row["multiplicity"] == 2)
    checks = {
        "whole_degenerate_projector_group_found": repeated["multiplicity"] == 2,
        "projector_mass_invariant_to_basis_rotation": math.isclose(
            repeated["q_projector_mass"], repeated_rotated["q_projector_mass"],
            rel_tol=1e-12, abs_tol=1e-12,
        ),
        "projector_tau_matches_resolvent": math.isclose(
            tau_grouped, tau_direct, rel_tol=1e-10, abs_tol=1e-10,
        ),
        "rotated_projector_tau_matches_resolvent": math.isclose(
            sum(row["q_projector_mass"] / (row["eigenvalue_mean"] + WEIGHT_DECAY)
                for row in rotated_groups),
            tau_direct, rel_tol=1e-10, abs_tol=1e-10,
        ),
    }

    # Uniform eight-pattern counts give a seven-fold repeated Gram eigenvalue.
    uniform = spectral_geometry([64] * 8)
    checks["sevenfold_uniform_spectrum_grouped"] = (
        len(uniform["target_eigenspaces"]) == 1
        and uniform["target_eigenspaces"][0]["multiplicity"] == 7
        and math.isclose(uniform["target_eigenspaces"][0]["q_projector_mass"], 1.0,
                         rel_tol=0, abs_tol=1e-12)
        and uniform["tau_projector_resolvent_abs_error"] <= 1e-10
    )

    signflip = exact_signflip_test(np.asarray([1.0] + [0.0] * (N_PAIRS - 1)))
    checks["exact_signflip_enumerates_all_2_to_16"] = (
        signflip["total_sign_assignments"] == 65_536
        and signflip["extreme_sign_assignments"] == 65_536
        and signflip["two_sided_exact_p"] == 1.0
    )
    km_times = [100.0, 200.0, 500.0, TAU]
    km_events = [1, 1, 1, 0]
    checks["km_rmst_equals_mean_min_under_admin_censoring"] = math.isclose(
        km_rmst(km_times, km_events, TAU),
        float(np.mean(np.minimum(km_times, TAU))),
        rel_tol=0, abs_tol=1e-10,
    )
    mid_censor_rmst = km_rmst([100.0, 200.0, 400.0, TAU], [1, 0, 1, 0], TAU)
    checks["km_rmst_updates_risk_after_mid_followup_censoring"] = math.isclose(
        mid_censor_rmst, 5800.0, rel_tol=0, abs_tol=1e-10
    )
    checks["holm_two_endpoint_adjustment"] = holm_adjust_two({"a": 0.01, "b": 0.04}) == {
        "a": 0.02, "b": 0.04
    }
    constant_bootstrap = crossed_pair_common_seed_bootstrap(
        np.ones((N_PAIRS, len(N_SEEDS))), replicates=64, seed=9
    )
    checks["crossed_bootstrap_preserves_constant_paired_effect"] = (
        constant_bootstrap["interval"] == [1.0, 1.0]
    )
    return {"checks": checks, "all_checks_pass": all(checks.values())}


def analyze(manifest_path: Path, training_path: Path, outdir: Path,
            make_figures: bool = True) -> dict[str, Any] | None:
    outdir.mkdir(parents=True, exist_ok=True)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen E5 manifest is missing: {manifest_path}")
    if not training_path.is_file():
        training = {"status": "not_started", "planned_runs": None, "completed_runs": 0}
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        progress_path = progress_only(manifest, training, manifest_path, outdir, "training result file is missing")
        print(f"E5 pending; wrote metadata only: {progress_path}")
        return None

    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    training = json.loads(training_path.read_text(encoding="utf-8"))
    expected_manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    completion = (
        training.get("status") == "complete"
        and training.get("planned_runs") == N_RUNS
        and training.get("completed_runs") == N_RUNS
    )
    if not completion:
        progress_path = progress_only(manifest, training, manifest_path, outdir,
                                      "training is not complete; partial scientific outcomes were not inspected")
        print(f"E5 pending; wrote metadata only: {progress_path}")
        return None
    # From this point the result must be a complete run; only now inspect records.
    records = training.get("records", [])
    if len(records) != N_RUNS:
        payload = {
            "analysis_status": "integrity_failure",
            "reason": "complete status and counters do not contain exactly 256 records",
            "training_status": training.get("status"),
            "planned_runs": training.get("planned_runs"),
            "completed_runs": training.get("completed_runs"),
            "record_count": len(records),
            "manifest_sha256_matches": training.get("manifest_sha256") == expected_manifest_sha,
        }
        outdir.mkdir(parents=True, exist_ok=True)
        output = outdir / "target_alignment_analysis.json"
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    outdir.mkdir(parents=True, exist_ok=True)
    groups_by_cid, manifest_summary = manifest_grid(manifest)
    record_summary = complete_grid(records, groups_by_cid)
    source_hashes = current_source_hashes(training)
    manifest_hash_match = training.get("manifest_sha256") == expected_manifest_sha
    generator_provenance = generator_source_provenance(manifest, expected_manifest_sha)
    root_acceptance = root_geometry_acceptance_check(manifest, training)
    manifest_config_checks = exact_config_check(manifest)
    manifest_metadata_checks = {
        "status_frozen_before_training": manifest.get("status") == "frozen_before_training",
        "n_pairs_16": manifest.get("n_pairs") == N_PAIRS,
        "init_seeds_0_to_7": manifest.get("init_seeds") == list(N_SEEDS),
        "engine_batched": manifest.get("training_engine") == "batched",
        "event_definition_is_frozen": manifest.get("event_definition") == {
            "threshold": ONSET_THRESHOLD,
            "consecutive_evaluations": ONSET_WINDOW,
        },
        "all_training_config_fields_match": all(manifest_config_checks.values()),
        "manifest_checksum_matches_training_record": manifest_hash_match,
        "generator_docstring_sha_divergence_reconciled_by_note": generator_provenance["all_checks_pass"],
        "manifest_and_training_root_geometry_acceptance_match": root_acceptance["checks"]["all_checks_pass"],
    }
    if not manifest_summary["checks"]["all_checks_pass"] or not record_summary["checks"]["all_checks_pass"]:
        failure = {
            "analysis_status": "integrity_failure",
            "analysis_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_metadata_checks": manifest_metadata_checks,
            "manifest_grid": manifest_summary,
            "training_grid": record_summary,
            "source_hashes": source_hashes,
            "generator_source_provenance": generator_provenance,
            "root_geometry_acceptance_reconciliation": root_acceptance,
            "science_outcomes_computed": False,
        }
        output = outdir / "target_alignment_analysis.json"
        output.write_text(json.dumps(jsonable(failure), ensure_ascii=False, indent=2), encoding="utf-8")
        report = outdir / "target_alignment_analysis.md"
        report.write_text(
            "# E5 target-alignment analysis\n\n"
            "Outcome analysis was withheld because the frozen manifest or completed training grid failed integrity checks. "
            "See `target_alignment_analysis.json` for the exact failing checks.\n",
            encoding="utf-8",
        )
        return failure

    geometry_by_cid, pair_geometry_rows, geometry_checks = audit_geometry(groups_by_cid)
    history_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    history_checks = {}
    for record in records:
        key = (int(record["cid"]), int(record["seed"]))
        audit = history_audit(record)
        history_by_key[key] = audit
        history_checks[f"cid{key[0]}_seed{key[1]}"] = audit["checks"]
    all_history_checks_pass = all(all(row.values()) for row in history_checks.values())

    xy_run_audits, training_data_checks = audit_training_xy(records, groups_by_cid, training)
    test_hashes = compute_test_hashes(manifest, training)
    training_data_checks["checks"]["test_input_hash_matches"] = test_hashes["input_sha256_matches"]
    training_data_checks["checks"]["test_label_hash_matches"] = test_hashes["label_sha256_matches"]
    pair_rows, outcome_summary = aggregate_outcomes(
        records, groups_by_cid, pair_geometry_rows, history_by_key, geometry_by_cid, xy_run_audits
    )
    batch_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        batch_groups[int(record["cid"])].append(record)
    unique_batch_seconds = [float(rows[0]["batch_seconds"]) for rows in batch_groups.values()]
    runtime = {
        "individual_seed_runs": len(records),
        "unique_eight_seed_batches": len(batch_groups),
        "batch_seconds_record_repeats": len(records) - len(batch_groups),
        "deduplicated_training_call_seconds": float(sum(unique_batch_seconds)),
        "deduplicated_training_call_hours": float(sum(unique_batch_seconds) / 3600.0),
        "batch_seconds_median": float(np.median(unique_batch_seconds)),
        "batch_seconds_min": float(min(unique_batch_seconds)),
        "batch_seconds_max": float(max(unique_batch_seconds)),
        "actual_seed_update_steps": int(sum(row["final_step"] for row in history_by_key.values())),
        "full_budget_seed_update_steps": int(N_RUNS * BUDGET),
        "early_stops_before_budget": int(sum(
            row["final_step"] < BUDGET for row in history_by_key.values()
        )),
        "events": int(sum(int(row["event"]) for row in records)),
        "max_peak_allocated_mib": float(max(float(row["peak_allocated_mib"]) for row in records)),
        "gpu_utilization_hours_recorded": False,
        "gpu_utilization_time_series_recorded": False,
    }
    all_integrity_checks = (
        all(manifest_metadata_checks.values())
        and source_hashes["all_recorded_hashes_match"]
        and generator_provenance["all_checks_pass"]
        and root_acceptance["checks"]["all_checks_pass"]
        and geometry_checks["all_checks_pass"]
        and all_history_checks_pass
        and all(training_data_checks["checks"].values())
        and outcome_summary["rmst_km_check_all_pairs"]
    )
    analysis = {
        "analysis_status": "complete",
        "analysis_valid_all_integrity_checks_pass": bool(all_integrity_checks),
        "analysis_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "E5 target-alignment matched count-multiset pairs",
        "estimand_scope": (
            "Target-aware refinement conditional on pair-matched raw lambda_min and full spectrum; "
            "not a causal test isolating raw lambda_min or projector mass alone."
        ),
        "inputs": {
            "manifest_path": str(manifest_path.relative_to(ROOT)),
            "manifest_sha256": expected_manifest_sha,
            "training_path": str(training_path.relative_to(ROOT)),
            "training_sha256": file_sha256(training_path),
            "manifest_status": manifest.get("status"),
            "training_status": training.get("status"),
            "training_engine": training.get("training_engine"),
        },
        "manifest_metadata_checks": manifest_metadata_checks,
        "manifest_training_config_checks": manifest_config_checks,
        "manifest_grid": manifest_summary,
        "training_grid": record_summary,
        "source_hashes": source_hashes,
        "generator_source_provenance": generator_provenance,
        "root_geometry_acceptance_reconciliation": root_acceptance,
        "stored_geometry_acceptance": training.get("geometry_acceptance"),
        "stored_manifest_geometry_acceptance": manifest.get("root_geometry_acceptance"),
        "geometry_checks": geometry_checks,
        "training_history_checks": {
            "all_256_histories_pass": all_history_checks_pass,
            "records_with_failed_checks": {
                key: row for key, row in history_checks.items() if not all(row.values())
            },
        },
        "training_data_checks": training_data_checks,
        "test_dataset_hashes": test_hashes,
        "runtime": runtime,
        "outcomes": outcome_summary,
        "pairs": pair_rows,
        "runs": make_run_rows(records, history_by_key, xy_run_audits),
        "interpretation_limits": [
            "The independent unit is one of 16 matched count-multiset pairs; the eight seeds are nested and share seed IDs across all pairs.",
            "The exact sign-flip test is two-sided and relies on sign symmetry of pair-level differences under the null.",
            "The percentile interval resamples pairs and a common seed vector, reusing that seed vector across all sampled pairs within each replicate.",
            "RMST uses observed onset for events and administrative censoring at 15,000 for non-events; its mean-min definition was checked against KM area.",
            "Raw lambda_min and the full spectrum match within each pair but can vary across pairs. E5 tests target-aware refinement conditional on this matched geometry, not an isolated causal effect of raw lambda_min.",
            "The assignment changes degree-two structure; matching global feature marginals does not fix label-conditional nuisance correlations or prove the MLP follows the fixed-feature modal path.",
            "The frozen generator SHA differs from the current generator file because of a docstring-only correction. The cited provenance note binds both hashes, verifies the archived frozen bytes and AST equivalence after stripping docstrings, and records no design/configuration change; runtime source hashes are audited separately.",
            "Training-call seconds are deduplicated batch wall times, not CUDA kernel time or GPU-utilization hours.",
        ],
    }
    # The training root stores a manifest path string; the exact manifest digest was
    # independently computed above from the frozen manifest bytes.
    analysis["inputs"]["training_manifest_sha256_matches"] = manifest_hash_match
    analysis["runtime"]["per_run_budget_updates"] = BUDGET
    analysis["analysis_history_hash_source"] = "Per-run hashes were recomputed from _parity_decisive_v2.build_from_counts outputs."
    analysis["test_dataset_hashes"]["matches_training_root"] = (
        test_hashes["input_sha256_matches"] and test_hashes["label_sha256_matches"]
    )

    json_path = outdir / "target_alignment_analysis.json"
    json_path.write_text(json.dumps(jsonable(analysis), ensure_ascii=False, indent=2), encoding="utf-8")
    pair_csv_rows = []
    for row in pair_rows:
        pair_csv_rows.append({key: value for key, value in row.items()
                              if key not in ("fast_outcomes", "slow_outcomes", "event_rate_rmst_input_margins_by_seed")})
    write_csv(outdir / "target_alignment_analysis_pairs.csv", pair_csv_rows)
    write_csv(outdir / "target_alignment_analysis_runs.csv", analysis["runs"])
    md_path = outdir / "target_alignment_analysis.md"
    md_path.write_text(markdown_report(analysis), encoding="utf-8")
    figure_paths = write_plot(outdir, pair_rows, outcome_summary) if make_figures else []
    analysis["figures"] = figure_paths
    # Rewrite JSON once plot availability is known.
    json_path.write_text(json.dumps(jsonable(analysis), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {json_path.resolve()}")
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--progress", action="store_true",
                        help="write status/provenance metadata only; do not access run records")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        result = self_check()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["all_checks_pass"]:
            raise SystemExit(1)
        return
    if args.progress:
        path = metadata_progress(args.manifest, args.training, args.outdir)
        print(f"E5 metadata-only progress: {path}")
        return
    analyze(args.manifest, args.training, args.outdir, make_figures=not args.no_plot)


if __name__ == "__main__":
    main()
