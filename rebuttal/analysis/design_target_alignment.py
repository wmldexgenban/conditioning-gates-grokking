"""Outcome-blind CPU geometry pilot for target-aligned sparse-parity pairs.

This script reads only the count-vector fields needed to exclude prior designs
from the specified legacy manifests. It does not inspect or train on any E5
outcomes. The pilot is deliberately separate from the frozen E2/E3/E4 files;
it writes only ``target_alignment_feasibility_pilot.{json,md}``.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
N = 512
SUPPORT = (0, 3, 7)
N_BITS = 3
WEIGHT_DECAY = 0.01
LAMBDA_MIN_RANGE = (0.015, 0.060)
COVERAGE_RANGE = (0.55, 0.90)
MIN_TAU_RELATIVE_GAP = 0.10
SEED = 2026102701

# Match src.parity_conditioning.support_characters: increasing subset size,
# then lexicographic order over the three support coordinates.
MASKS = tuple(mask for size in (1, 2, 3)
              for mask in range(1, 1 << N_BITS) if mask.bit_count() == size)
PATTERN_BITS = ((np.arange(8)[:, None] >> np.arange(N_BITS)) & 1).astype(np.int8)
WALSH = np.stack([
    (-1.0) ** np.sum(PATTERN_BITS[:, [j for j in range(N_BITS) if mask & (1 << j)]], axis=1)
    for mask in MASKS
], axis=1) / np.sqrt(7.0)
TARGET_COL = MASKS.index(0b111)
POSITIVE_CODES = tuple(i for i in range(8) if i.bit_count() % 2 == 1)
NEGATIVE_CODES = tuple(i for i in range(8) if i.bit_count() % 2 == 0)

EXCLUSION_PATHS = (
    "results/decisive_parity/parity_decisive.json",
    "results/decisive_parity_v2/parity_decisive_v2.json",
    "results/decisive_parity_v2/parity_decisive_dense.json",
    "results/parity_dose_response/dose_response_merged.json",
    "rebuttal/results/paired_design_geometry.json",
)
JSON_OUT = ROOT / "rebuttal/results/target_alignment_feasibility_pilot.json"
MD_OUT = ROOT / "rebuttal/results/target_alignment_feasibility_pilot.md"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record_counts(data: dict[str, Any], path: Path) -> list[tuple[int, ...]]:
    found: list[tuple[int, ...]] = []
    for comp in data.get("compositions", []):
        if "counts" in comp:
            found.append(tuple(int(x) for x in comp["counts"]))
    for dose in data.get("doses", []):
        if "counts" in dose:
            found.append(tuple(int(x) for x in dose["counts"]))
    for key in ("minimum_count_matched_pairs", "two_smallest_counts_exactly_matched_pairs"):
        for pair in data.get(key, []):
            for arm in ("low", "high"):
                if arm in pair and "counts" in pair[arm]:
                    found.append(tuple(int(x) for x in pair[arm]["counts"]))
    if not found:
        raise ValueError(f"No legacy count vectors found in {path}")
    return found


def load_exclusions() -> tuple[set[tuple[int, ...]], dict[str, Any]]:
    exact: set[tuple[int, ...]] = set()
    multiset: set[tuple[int, ...]] = set()
    details = []
    for rel in EXCLUSION_PATHS:
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(f"Required legacy count manifest is missing: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = _record_counts(data, path)
        exact.update(rows)
        multiset.update(tuple(sorted(row)) for row in rows)
        details.append({
            "path": rel,
            "count_vector_fields_used": ["compositions[].counts", "doses[].counts",
                                         "E2 pair arms[].counts"],
            "vectors_found": len(rows),
            "sha256": sha256(path),
        })
    return multiset, {
        "paths_and_fields": details,
        "unique_exact_count_vectors": len(exact),
        "unique_sorted_count_multisets_excluded": len(multiset),
        "exclusion_rule": "Exclude every prior vector and every permutation-equivalent count multiset.",
    }


def make_pool(n_draws: int, seed: int) -> tuple[np.ndarray, dict[tuple[int, ...], dict[str, Any]]]:
    """Generate count multisets with four disjoint, equal-gap value pairs.

    The structured family permits an exact all-eight-cell degree-two Walsh
    perturbation: pair the four + cells of one degree-two character bijectively
    with its four - cells, then swap one common-gap low/high count pair per link.
    """
    rng = np.random.default_rng(seed)
    batch = 20_000
    generated: dict[tuple[int, ...], dict[str, Any]] = {}
    left = n_draws
    while left:
        n = min(left, batch)
        delta = rng.integers(4, 49, size=n)
        low_total = 256 - 2 * delta
        alpha = np.exp(rng.uniform(np.log(0.05), np.log(8.0), (n, 4)))
        raw = rng.gamma(alpha, 1.0)
        p = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-300)
        lows = 1 + np.floor(p * (low_total[:, None] - 4)).astype(np.int64)
        lows[np.arange(n), np.argmax(p, axis=1)] += low_total - lows.sum(axis=1)
        for row in range(n):
            gap = int(delta[row])
            low_values = tuple(int(value) for value in lows[row])
            matched_pairs = tuple((value, value + gap) for value in low_values)
            multiset = tuple(sorted(value for pair in matched_pairs for value in pair))
            generated.setdefault(multiset, {
                "equal_gap": gap,
                "matched_value_pairs": [list(pair) for pair in matched_pairs],
            })
        left -= n
    keys = list(generated)
    rng.shuffle(keys)
    pool = np.asarray(keys, dtype=np.int64)
    return pool, generated


def multiset_geometry(counts: np.ndarray) -> dict[str, Any]:
    p = counts.astype(np.float64) / N
    gram = np.einsum("i,ij,ik->jk", p, WALSH, WALSH)
    eigvals = np.linalg.eigvalsh(gram)
    entropy = float(-np.sum(p * np.log(p)))
    return {
        "entropy_nats": entropy,
        "coverage": float(np.exp(entropy) / 8.0),
        "lambda_min_raw": float(eigvals[0]),
        "lambda_min_plus_1e_8": float(eigvals[0] + 1e-8),
        "eigenvalues_ascending": eigvals.tolist(),
        "gram_trace": float(np.trace(gram)),
    }


def spectral_record(assigned_counts: tuple[int, ...]) -> dict[str, Any]:
    p = np.asarray(assigned_counts, dtype=np.float64) / N
    gram = np.einsum("i,ij,ik->jk", p, WALSH, WALSH)
    eigvals, eigvecs = np.linalg.eigh(gram)
    weights = np.square(eigvecs[TARGET_COL, :])
    groups: list[dict[str, Any]] = []
    for index, value in enumerate(eigvals):
        if not groups:
            groups.append({"indices": [index], "values": [float(value)]})
            continue
        prev = groups[-1]["values"][-1]
        tol = 1e-10 + 1e-8 * max(abs(float(value)), abs(prev))
        if abs(float(value) - prev) <= tol:
            groups[-1]["indices"].append(index)
            groups[-1]["values"].append(float(value))
        else:
            groups.append({"indices": [index], "values": [float(value)]})
    q_rows = []
    for group in groups:
        idx = group["indices"]
        q = float(np.sum(weights[idx]))
        mu = float(np.mean(group["values"]))
        q_rows.append({
            "mu": mu,
            "multiplicity": len(idx),
            "q_projector_mass": q,
            "eigenvalue_min": float(min(group["values"])),
            "eigenvalue_max": float(max(group["values"])),
        })
    q_total = sum(row["q_projector_mass"] for row in q_rows)
    for row in q_rows:
        row["q_projector_mass"] /= q_total
    tau = float(sum(row["q_projector_mass"] / (row["mu"] + WEIGHT_DECAY)
                    for row in q_rows))
    return {
        "eigenvalues_ascending": eigvals.tolist(),
        "target_eigenspace_weights": q_rows,
        "target_modal_tau_wd_0_01": tau,
        "target_min_eigenspace_mass": q_rows[0]["q_projector_mass"],
    }


def target_tau_closed_form(assigned_counts: tuple[int, ...]) -> float:
    """Resolvent diagonal from the 8-pattern Walsh compression identity."""
    values = np.asarray(assigned_counts, dtype=np.float64)
    diagonal = 1.0 / ((8.0 / 7.0) * values / N + WEIGHT_DECAY)
    target_sign = np.asarray([(-1.0) ** int(code).bit_count() for code in range(8)])
    return float((diagonal.sum() - (target_sign @ diagonal) ** 2 / diagonal.sum()) / 8.0)


def modal_response_record(spectral: dict[str, Any]) -> dict[str, Any]:
    times = np.logspace(-2, 4, 301)
    mu = np.asarray([row["mu"] for row in spectral["target_eigenspace_weights"]])
    q = np.asarray([row["q_projector_mass"] for row in spectral["target_eigenspace_weights"]])
    plateau_mass = q * mu / (mu + WEIGHT_DECAY)
    response = np.sum(
        plateau_mass[:, None] * (1.0 - np.exp(-(mu + WEIGHT_DECAY)[:, None] * times[None, :])),
        axis=0,
    )
    tau = spectral["target_modal_tau_wd_0_01"]
    return {
        "r_infinity": float(1.0 - WEIGHT_DECAY * tau),
        "r_t_grid_logspace_1e_minus2_to_1e4_301": response.tolist(),
    }


def assignment_stats(counts: tuple[int, ...]) -> dict[str, Any]:
    odd_sum = int(sum(counts[i] for i in POSITIVE_CODES))
    even_sum = int(N - odd_sum)
    bit_ones = [int(sum(counts[i] * int(PATTERN_BITS[i, j]) for i in range(8)))
                for j in range(N_BITS)]
    positive_partition = tuple(sorted(counts[i] for i in POSITIVE_CODES))
    negative_partition = tuple(sorted(counts[i] for i in NEGATIVE_CODES))
    return {
        "positive_label_count": odd_sum,
        "negative_label_count": even_sum,
        "positive_partition_counts": positive_partition,
        "negative_partition_counts": negative_partition,
        "bit_ones_by_support_slot": bit_ones,
        "signed_input_signal_sum_by_support_slot": [N - 2 * value for value in bit_ones],
    }


def all_partitions(counts: tuple[int, ...]) -> list[dict[str, Any]]:
    rows = []
    for chosen in itertools.combinations(range(8), 4):
        complement = tuple(i for i in range(8) if i not in chosen)
        pos = tuple(sorted(counts[i] for i in chosen))
        neg = tuple(sorted(counts[i] for i in complement))
        rows.append({"positive_indices": chosen, "negative_indices": complement,
                     "positive_sum": int(sum(pos)), "positive_counts": pos,
                     "negative_counts": neg})
    return rows


def best_exact_moment_pair(counts: tuple[int, ...], recipe: dict[str, Any]) -> dict[str, Any] | None:
    """Enumerate the constructive degree-two Walsh pairings for one multiset."""
    value_pairs = [tuple(int(x) for x in pair) for pair in recipe["matched_value_pairs"]]
    if any(high - low != recipe["equal_gap"] for low, high in value_pairs):
        raise AssertionError("Pool's four equal-gap pairs are malformed")
    candidates: list[dict[str, Any]] = []
    for mask in (0b011, 0b101, 0b110):
        plus_codes = tuple(code for code in range(8)
                           if (-1) ** (code & mask).bit_count() == 1)
        minus_codes = tuple(code for code in range(8)
                            if (-1) ** (code & mask).bit_count() == -1)
        for minus_perm in itertools.permutations(minus_codes):
            cell_pairs = tuple(zip(plus_codes, minus_perm))
            for low_perm in itertools.permutations(value_pairs):
                for orientation in (1, -1):
                    arm_a = [0] * 8
                    arm_b = [0] * 8
                    for (plus, minus), (low, high) in zip(cell_pairs, low_perm):
                        if orientation == 1:
                            arm_a[plus], arm_a[minus] = low, high
                            arm_b[plus], arm_b[minus] = high, low
                        else:
                            arm_a[plus], arm_a[minus] = high, low
                            arm_b[plus], arm_b[minus] = low, high
                    arm_a_t, arm_b_t = tuple(arm_a), tuple(arm_b)
                    if tuple(sorted(arm_a_t)) != counts or tuple(sorted(arm_b_t)) != counts:
                        raise AssertionError("Paired assignment changed the count multiset")
                    stats_a, stats_b = assignment_stats(arm_a_t), assignment_stats(arm_b_t)
                    if (stats_a["positive_label_count"] != stats_b["positive_label_count"]
                            or stats_a["negative_label_count"] != stats_b["negative_label_count"]
                            or stats_a["bit_ones_by_support_slot"] != stats_b["bit_ones_by_support_slot"]):
                        raise AssertionError("Pair did not preserve exact class and bit sums")
                    if (stats_a["positive_partition_counts"] == stats_b["negative_partition_counts"]
                            and stats_a["negative_partition_counts"] == stats_b["positive_partition_counts"]):
                        continue
                    tau_a = target_tau_closed_form(arm_a_t)
                    tau_b = target_tau_closed_form(arm_b_t)
                    if tau_a <= tau_b:
                        fast_arm, slow_arm = arm_a_t, arm_b_t
                        fast_stats, slow_stats = stats_a, stats_b
                    else:
                        fast_arm, slow_arm = arm_b_t, arm_a_t
                        fast_stats, slow_stats = stats_b, stats_a
                    rel_gap = max(tau_a, tau_b) / min(tau_a, tau_b) - 1.0
                    if rel_gap < MIN_TAU_RELATIVE_GAP:
                        continue
                    diff = np.asarray(slow_arm, dtype=np.int64) - np.asarray(fast_arm, dtype=np.int64)
                    walsh_moments = {
                        str(m): int(sum(int(diff[code]) * (-1) ** (code & m).bit_count()
                                       for code in range(8)))
                        for m in range(8)
                    }
                    if any(walsh_moments[str(m)] != 0 for m in (0, 1, 2, 4, 7)):
                        raise AssertionError("Expected DC, support-bit, and target moments to be zero")
                    candidates.append({
                        "arm_fast": fast_arm,
                        "arm_slow": slow_arm,
                        "fast_stats": fast_stats,
                        "slow_stats": slow_stats,
                        "fast_tau_closed_form": min(tau_a, tau_b),
                        "slow_tau_closed_form": max(tau_a, tau_b),
                        "tau_relative_gap": rel_gap,
                        "same_value_partition": (
                            fast_stats["positive_partition_counts"] == slow_stats["positive_partition_counts"]
                            and fast_stats["negative_partition_counts"] == slow_stats["negative_partition_counts"]
                        ),
                        "count_difference_by_pattern_code_0_to_7_slow_minus_fast": diff.tolist(),
                        "walsh_moment_differences_by_mask_0_to_7_slow_minus_fast": walsh_moments,
                        "degree_two_masks_changed": [m for m in (3, 5, 6)
                                                      if walsh_moments[str(m)] != 0],
                        "targeted_degree_two_mask": mask,
                        "equal_gap": int(recipe["equal_gap"]),
                    })
    if not candidates:
        return None
    same_partition_candidates = [row for row in candidates if row["same_value_partition"]]
    pool = same_partition_candidates or candidates
    pool.sort(key=lambda row: (
        -row["tau_relative_gap"],
        row["arm_fast"], row["arm_slow"],
    ))
    chosen = pool[0]
    chosen["fast_spectral"] = spectral_record(chosen["arm_fast"])
    chosen["slow_spectral"] = spectral_record(chosen["arm_slow"])
    for arm_key, spectral_key, tau_key in (
        ("arm_fast", "fast_spectral", "fast_tau_closed_form"),
        ("arm_slow", "slow_spectral", "slow_tau_closed_form"),
    ):
        arm = np.asarray(chosen[arm_key], dtype=np.float64) / N
        gram = np.einsum("i,ij,ik->jk", arm, WALSH, WALSH)
        tau_resolvent = float(np.linalg.solve(
            gram + WEIGHT_DECAY * np.eye(7), np.eye(7)[:, TARGET_COL])[TARGET_COL])
        if not np.isclose(tau_resolvent, chosen[spectral_key]["target_modal_tau_wd_0_01"],
                          rtol=1e-10, atol=1e-10):
            raise AssertionError("Closed-form resolvent and eigenspace-weight tau disagree")
        if not np.isclose(tau_resolvent, chosen[tau_key], rtol=1e-10, atol=1e-10):
            raise AssertionError("Closed-form 8-pattern tau and Gram resolvent disagree")
    return chosen


def arm_record(counts: tuple[int, ...], stats: dict[str, Any], spectral: dict[str, Any],
               geometry: dict[str, Any]) -> dict[str, Any]:
    return {
        "counts_by_pattern_code_0_to_7": list(counts),
        "positive_label_count_y1_odd_parity": stats["positive_label_count"],
        "negative_label_count_y0_even_parity": stats["negative_label_count"],
        "positive_partition_counts_sorted": list(stats["positive_partition_counts"]),
        "negative_partition_counts_sorted": list(stats["negative_partition_counts"]),
        "bit_ones_by_support_slot_[0,3,7]": stats["bit_ones_by_support_slot"],
        "signed_input_signal_sum_by_support_slot_[0,3,7]": stats["signed_input_signal_sum_by_support_slot"],
        "entropy_nats": geometry["entropy_nats"],
        "coverage": geometry["coverage"],
        "lambda_min_raw": geometry["lambda_min_raw"],
        "lambda_min_plus_1e_8": geometry["lambda_min_plus_1e_8"],
        "eigenvalues_ascending": geometry["eigenvalues_ascending"],
        "target_eigenspace_weights": spectral["target_eigenspace_weights"],
        "target_modal_tau_wd_0_01": spectral["target_modal_tau_wd_0_01"],
        "target_min_eigenspace_mass": spectral["target_min_eigenspace_mass"],
    }


def serialize_candidate(counts: tuple[int, ...], pair: dict[str, Any],
                        geometry: dict[str, Any], pair_id: int,
                        partition_diag: dict[str, Any]) -> dict[str, Any]:
    fast = pair["arm_fast"]
    slow = pair["arm_slow"]
    sf, ss = pair["fast_stats"], pair["slow_stats"]
    qf = pair["fast_spectral"]["target_eigenspace_weights"]
    qs = pair["slow_spectral"]["target_eigenspace_weights"]
    response_fast = modal_response_record(pair["fast_spectral"])
    response_slow = modal_response_record(pair["slow_spectral"])
    response_delta = np.asarray(response_fast["r_t_grid_logspace_1e_minus2_to_1e4_301"]) - np.asarray(
        response_slow["r_t_grid_logspace_1e_minus2_to_1e4_301"])
    return {
        "pair_id": pair_id,
        "count_multiset_ascending": list(counts),
        "count_multiset_sha256": hashlib.sha256(",".join(map(str, counts)).encode()).hexdigest(),
        "unlabeled_order_statistics": {
            "counts_ascending": list(counts),
            "smallest_k_sums_k1_to8": [int(sum(counts[:k])) for k in range(1, 9)],
            "largest_k_sums_k1_to8": [int(sum(counts[-k:])) for k in range(1, 9)],
            "minimum_count": int(counts[0]), "second_minimum_count": int(counts[1]),
            "maximum_count": int(counts[-1]),
        },
        "label_partition_assignment": {
            "positive_count_sum_group": int(sf["positive_label_count"]),
            "arms_share_same_positive_value_partition": pair["same_value_partition"],
            "complement_partition_excluded": True,
            "enumeration_diagnostics": partition_diag,
        },
        "fourier_invariant_check": {
            "count_difference_slow_minus_fast_by_pattern_code_0_to_7": pair[
                "count_difference_by_pattern_code_0_to_7_slow_minus_fast"],
            "unnormalized_walsh_moment_difference_by_mask_0_to_7": pair[
                "walsh_moment_differences_by_mask_0_to_7_slow_minus_fast"],
            "masks": "0=DC; 1,2,4=single support bits; 3,5,6=degree-two; 7=target parity",
            "target_and_single_bit_moments_are_exactly_zero": True,
            "degree_two_masks_changed": pair["degree_two_masks_changed"],
            "targeted_degree_two_mask": pair["targeted_degree_two_mask"],
        },
        "target_modal_response_diagnostic": {
            "fast_geometry_definition": "lower target tau; a design label, not a claim that every t or MLP onset is faster",
            "r_infinity_fast": response_fast["r_infinity"],
            "r_infinity_slow": response_slow["r_infinity"],
            "r_infinity_fast_minus_slow": response_fast["r_infinity"] - response_slow["r_infinity"],
            "time_grid": "logspace(-2,4,301)",
            "r_t_fast": response_fast["r_t_grid_logspace_1e_minus2_to_1e4_301"],
            "r_t_slow": response_slow["r_t_grid_logspace_1e_minus2_to_1e4_301"],
            "r_t_fast_minus_slow_min": float(np.min(response_delta)),
            "r_t_fast_minus_slow_max": float(np.max(response_delta)),
            "r_t_fast_minus_slow_all_nonnegative": bool(np.all(response_delta >= -1e-12)),
            "r_t_fast_minus_slow_sign_changes": int(np.sum(
                np.signbit(response_delta[:-1]) != np.signbit(response_delta[1:]))),
        },
        "selection": {
            "criterion": "same count multiset; exact y=0/y=1 counts; exact support-bit sums; tau ratio >= 1.10",
            "tau_relative_gap_slow_over_fast_minus1": pair["tau_relative_gap"],
            "target_min_mass_abs_gap_secondary_only": abs(
                pair["slow_spectral"]["target_min_eigenspace_mass"]
                - pair["fast_spectral"]["target_min_eigenspace_mass"]),
        },
        "fast_geometry": arm_record(fast, sf, pair["fast_spectral"], geometry),
        "slow_geometry": arm_record(slow, ss, pair["slow_spectral"], geometry),
        "ambient_16_bit_signal_margins": {
            "support_slots_original_bits_0_3_7": "Exact from the selected support-pattern count assignments; values are listed on each arm.",
            "nuisance_slots_original_bits_1_2_4_5_6_8_9_10_11_12_13_14_15": {
                "exact_matching_feasible": True,
                "construction": "Keep the existing same-seed build_from_counts path unchanged. Its nuisance matrix and final permutation are shared across paired arms, so all 13 global nuisance-bit sums match exactly.",
                "numeric_sums": "The training runner should log realized per-bit sums for both arms.",
                "label_conditional_nuisance_margins": "Not held fixed; label-specific nuisance correlations can differ across arms.",
            },
            "all_16_input_bit_marginals_exactly_matchable": True,
        },
        "paired_differences_slow_minus_fast": {
            "positive_label_count": ss["positive_label_count"] - sf["positive_label_count"],
            "negative_label_count": ss["negative_label_count"] - sf["negative_label_count"],
            "bit_ones_by_support_slot_[0,3,7]": [b - a for a, b in zip(
                sf["bit_ones_by_support_slot"], ss["bit_ones_by_support_slot"])],
            "coverage": 0.0,
            "entropy_nats": 0.0,
            "eigenvalues_max_abs_difference": float(np.max(np.abs(
                np.asarray(pair["fast_spectral"]["eigenvalues_ascending"])
                - np.asarray(pair["slow_spectral"]["eigenvalues_ascending"]))
            )),
            "lambda_min": 0.0,
            "target_tau": pair["slow_spectral"]["target_modal_tau_wd_0_01"]
            - pair["fast_spectral"]["target_modal_tau_wd_0_01"],
            "target_q_max_abs_difference_by_eigenspace_index": (
                float(max(abs(a["q_projector_mass"] - b["q_projector_mass"])
                          for a, b in zip(qf, qs))) if len(qf) == len(qs) else None
            ),
            "target_min_eigenspace_mass": pair["slow_spectral"]["target_min_eigenspace_mass"]
            - pair["fast_spectral"]["target_min_eigenspace_mass"],
        },
    }


def markdown_report(data: dict[str, Any]) -> str:
    responses = [row["target_modal_response_diagnostic"] for row in data["preliminary_pairs"]]
    r_delta_min = min((row["r_t_fast_minus_slow_min"] for row in responses), default=float("nan"))
    r_delta_max = max((row["r_t_fast_minus_slow_max"] for row in responses), default=float("nan"))
    rinf_delta_min = min((row["r_infinity_fast_minus_slow"] for row in responses), default=float("nan"))
    rinf_delta_max = max((row["r_infinity_fast_minus_slow"] for row in responses), default=float("nan"))
    nonnegative_count = sum(row["r_t_fast_minus_slow_all_nonnegative"] for row in responses)
    lines = [
        "# Target alignment geometry feasibility pilot",
        "",
        f"Generated {data['created_utc']} (UTC). This is an outcome-blind CPU geometry pilot; no new E5 training outcomes were read and no model was trained.",
        "",
        "## Design and controls",
        "",
        "- N=512, support [0,3,7], all 8 support patterns present, 16-bit input setting recorded for the downstream run, seven non-DC Walsh characters scaled by sqrt(7).",
        "- For each candidate, both arms use the exact same sorted eight-cell count multiset. This fixes entropy, every permutation-invariant tail statistic, and the complete unlabelled Gram spectrum.",
        "- Each multiset is four low values v_i and their equal-gap partners v_i+delta, with sum(v_i)=256-2delta. For one degree-two Walsh character chi_ij, biject its four + cells with its four - cells, assign one low/high pair per bijection, and swap each pair across arms. The full eight-cell count difference is exactly +/-delta*chi_ij, so DC, all three single-bit moments, and target-parity moment are zero. The code verifies all eight Walsh moments.",
        "- Counts are excluded if their exact vector or any permutation-equivalent multiset occurs in the legacy parity v1/v2/dense/dose or E2 design manifests. Only their count fields were used for exclusion.",
        "- Each multiset is used once. Candidate selection uses only geometry: lambda_min and coverage bounds, exact matching checks, then maximum target-tau relative gap; target minimum-eigenspace mass is a secondary descriptor. The assignment changes degree-two structure, so it does not isolate q from every other design feature.",
        "- Complementary 4/4 positive-negative value partitions are not treated as effective paired contrasts.",
        "",
        "## Feasibility",
        "",
        f"- Unique sorted multisets generated: {data['pool']['unique_multisets_generated']:,}.",
        f"- Multisets inside lambda_min and coverage bands and not previously used: {data['pool']['eligible_before_alignment_search']:,}.",
        f"- Multisets with an exact-moment pair and >=10% target-tau gap found: {data['pool']['tau_separated_multisets_found']:,}.",
        f"- At least 16 independent multisets found: **{data['feasibility']['at_least_16_independent_pairs_feasible']}**.",
        f"- Secondary min-eigenspace target-mass gap >=0.05: {data['feasibility']['secondary_gap_ge_0_05_count']}/{len(data['preliminary_pairs'])} preliminary pairs.",
        f"- Preliminary lambda_min span: {data['feasibility']['preliminary_lambda_min_span']}.",
        f"- Across the selected bank, r_infinity fast-slow spans {rinf_delta_min:.5f}–{rinf_delta_max:.5f}; the 301-point r(t) fast-slow grid is nonnegative in {nonnegative_count}/{len(responses)} pairs, with pooled grid-difference range {r_delta_min:.3g}–{r_delta_max:.3g}.",
        "",
        "## Preliminary pairs for root review (not frozen)",
        "",
        "| Pair | lambda_min | Coverage | positive label count | tau fast -> slow | relative gap | min-eigenspace target-mass gap | exact bit margins |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for pair in data["preliminary_pairs"]:
        f = pair["fast_geometry"]
        s = pair["slow_geometry"]
        lines.append(
            f"| {pair['pair_id']} | {f['lambda_min_raw']:.5f} | {f['coverage']:.4f} | "
            f"{f['positive_label_count_y1_odd_parity']} | "
            f"{f['target_modal_tau_wd_0_01']:.3f} -> {s['target_modal_tau_wd_0_01']:.3f} | "
            f"{pair['selection']['tau_relative_gap_slow_over_fast_minus1']:.1%} | "
            f"{pair['selection']['target_min_mass_abs_gap_secondary_only']:.3f} | yes |"
        )
    lines.extend([
        "",
        "## Interpretation and next step",
        "",
        "This design holds raw lambda_min and the full unlabelled spectrum fixed within every pair while changing target projector weights and tau. The lower-tau arm is named fast_geometry by the pretraining rule. The selected bank's fixed-feature r(t) grid diagnostic is summarized above; lower tau does not generally imply uniformly faster response or predict MLP onset. The experiment can test whether target-relevant spectral refinement adds useful predictive information beyond raw lambda_min, but does not identify raw lambda_min as a unique causal variable. Root review is required before freezing target_alignment_design.json or starting training.",
        "",
        "The JSON companion records each arm's count vector, positive/negative counts, support-bit sums and signed sums, complete eigenvalue list, projector masses q, tau, order statistics, Fourier-moment differences, and all paired geometry differences. The existing same-seed builder fixes global nuisance-bit sums; it does not fix label-conditional nuisance correlations. The 8-seed training budget remains a planning target only.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-size", type=int, default=180_000)
    parser.add_argument("--eligible-target", type=int, default=48,
                        help="stop after this many geometry-valid separated multisets")
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if JSON_OUT.exists() or MD_OUT.exists():
        raise FileExistsError("Pilot output exists; refusing to overwrite it.")

    forbidden, exclusion_meta = load_exclusions()
    pool, recipes = make_pool(args.pool_size, args.seed)
    p = pool.astype(np.float64) / N
    grams = np.einsum("bi,ij,ik->bjk", p, WALSH, WALSH)
    eigvals = np.linalg.eigvalsh(grams)
    entropy = -np.sum(p * np.log(p), axis=1)
    coverage = np.exp(entropy) / 8.0
    in_bands = (
        (eigvals[:, 0] >= LAMBDA_MIN_RANGE[0])
        & (eigvals[:, 0] <= LAMBDA_MIN_RANGE[1])
        & (coverage >= COVERAGE_RANGE[0])
        & (coverage <= COVERAGE_RANGE[1])
    )
    before_exclusion = int(np.sum(in_bands))
    eligible_rows = [row for row, keep in zip(pool, in_bands)
                     if keep and tuple(int(x) for x in row) not in forbidden]
    rng = np.random.default_rng(args.seed ^ 0x5A17)
    if eligible_rows:
        rng.shuffle(eligible_rows)

    accepted: list[tuple[tuple[int, ...], dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    scanned = 0
    for row in eligible_rows:
        scanned += 1
        multiset = tuple(int(x) for x in row)
        geom = multiset_geometry(np.asarray(multiset, dtype=np.int64))
        # Exactly enumerate all 70 labelled 4/4 count partitions and group by
        # positive-label count. Complements are retained for the audit table,
        # then filtered out as paired contrasts during assignment selection.
        partitions = all_partitions(multiset)
        partition_sum_counts = Counter(item["positive_sum"] for item in partitions)
        pair = best_exact_moment_pair(multiset, recipes[multiset])
        partition_diag = {
            "labelled_4_4_partitions_enumerated": len(partitions),
            "unique_positive_value_splits": len({tuple(item["positive_counts"]) for item in partitions}),
            "unique_positive_count_sum_groups": len(partition_sum_counts),
            "largest_group_size": max(partition_sum_counts.values()),
            "selected_positive_count_sum_group_size": (
                int(partition_sum_counts.get(pair["fast_stats"]["positive_label_count"], 0))
                if pair is not None else 0
            ),
        }
        if pair is not None:
            accepted.append((multiset, pair, geom, partition_diag))
        if len(accepted) >= args.eligible_target:
            break

    # Pick a non-reused bank spanning the observed lambda range, with a fixed
    # geometry-only rule: evenly spaced ranks after sorting by lambda_min.
    accepted.sort(key=lambda item: (item[2]["lambda_min_raw"], item[0]))
    n_take = min(args.pairs, len(accepted))
    if n_take:
        rank_idxs = np.linspace(0, len(accepted) - 1, n_take).round().astype(int)
        selected = [accepted[int(i)] for i in rank_idxs]
    else:
        selected = []
    preliminary = [serialize_candidate(ms, pair, geom, i, partition_diag)
                   for i, (ms, pair, geom, partition_diag) in enumerate(selected, start=1)]

    if preliminary:
        lambda_values = [row["fast_geometry"]["lambda_min_raw"] for row in preliminary]
        min_mass_gaps = [row["selection"]["target_min_mass_abs_gap_secondary_only"]
                         for row in preliminary]
        lambda_span = [float(min(lambda_values)), float(max(lambda_values))]
    else:
        min_mass_gaps = []
        lambda_span = None

    data = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "initial_geometry_only_feasibility_pilot_not_frozen",
        "outcomes_read": False,
        "training_performed": False,
        "specification": {
            "N": N,
            "support": list(SUPPORT),
            "input_bits": 16,
            "all_support_patterns_present": True,
            "non_dc_walsh_masks_in_basis_order": list(MASKS),
            "normalization": "W=all 7 non-DC Walsh characters/sqrt(7); G=W.T@diag(counts/512)@W",
            "target_character_mask": 7,
            "weight_decay": WEIGHT_DECAY,
            "tau_definition": "tau=sum_j q_j/(mu_j+0.01), q_j=||P_j e_target||^2",
            "lambda_min_raw_range": list(LAMBDA_MIN_RANGE),
            "coverage_range": list(COVERAGE_RANGE),
            "minimum_tau_relative_gap": MIN_TAU_RELATIVE_GAP,
            "bit_marginal_matching": "exact sums of x_i and signed sums of (-1)^x_i for support slots corresponding to original bits [0,3,7]",
        },
        "pool": {
            "seed": args.seed,
            "requested_draws": args.pool_size,
            "unique_multisets_generated": len(pool),
            "multisets_in_spectral_coverage_bands_before_exclusion": before_exclusion,
            "eligible_before_alignment_search": len(eligible_rows),
            "eligible_multisets_scanned_for_alignment": scanned,
            "tau_separated_multisets_found": len(accepted),
            "stop_after_eligible_target": args.eligible_target,
        },
        "exclusions": exclusion_meta,
        "partition_enumeration": {
            "labelled_4_positive_4_negative_index_partitions_per_multiset": 70,
            "complementary_partition_rule": "A and B are the same unlabeled split if pos(A)=neg(B) and neg(A)=pos(B); such a pair is excluded.",
            "positive_sum_grouping": "Partitions are grouped by the exact sum assigned to y=1 odd-parity support patterns.",
        },
        "selection_protocol": {
            "pair_unit": "one disjoint count multiset per pair; two assignments are never reused",
            "candidate_construction": "four low/high count pairs with common gap; bijections between +/- cells of a degree-two Walsh character; swap all four pairs between arms",
            "hard_constraints": [
                "same count multiset in both arms",
                "exact positive and negative label counts",
                "exact support-bit marginal sums for all three support bits",
                "coverage in [0.55,0.90]",
                "raw lambda_min in [0.015,0.060]",
                "target tau slow/fast ratio >=1.10",
                "exclude any complementary 4/4 partition as a pair",
            ],
            "pair_choice": "prefer same positive/negative value partition if available; otherwise maximum tau relative gap; tie-break lexically. Minimum-eigenspace mass gap is descriptive only.",
            "bank_choice": "sort eligible unique multisets by raw lambda_min and select evenly spaced ranks to span the observed range",
            "secondary_only": "absolute target mass gap in the minimum eigenspace >=0.05; never a feasibility requirement",
            "known_important_limit": "Degree-two pattern structure changes with q/tau; label-specific nuisance correlations are not fixed. Do not claim that only q changed.",
        },
        "feasibility": {
            "at_least_16_independent_pairs_feasible": len(accepted) >= args.pairs,
            "requested_pairs": args.pairs,
            "selected_pairs": len(preliminary),
            "secondary_gap_ge_0_05_count": int(sum(gap >= 0.05 for gap in min_mass_gaps)),
            "preliminary_lambda_min_span": lambda_span,
            "observed_lambda_min_eligible_span": (
                [float(accepted[0][2]["lambda_min_raw"]), float(accepted[-1][2]["lambda_min_raw"])]
                if accepted else None
            ),
            "total_training_runs_if_16_pairs_x_2_arms_x_8_seeds": 256,
        },
        "preliminary_pairs": preliminary,
        "limitations": [
            "This is an initial geometry pilot, not the frozen training manifest; root review is required before finalization.",
            "The design tests whether target-weighted spectral refinement distinguishes outcomes at fixed raw lambda_min/full spectrum; it cannot establish raw lambda_min as a unique causal mechanism.",
            "The pilot computes supported-bit margins from count tables. The existing same-seed builder is expected to preserve global nuisance-bit sums; the training runner must record them, while label-conditional nuisance correlations remain uncontrolled.",
        ],
    }
    digest_payload = json.dumps(data, sort_keys=True, ensure_ascii=True).encode()
    data["pilot_payload_sha256_before_this_field"] = hashlib.sha256(digest_payload).hexdigest()
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    MD_OUT.write_text(markdown_report(data), encoding="utf-8")
    print(json.dumps({
        "json": str(JSON_OUT),
        "markdown": str(MD_OUT),
        "unique_multisets_generated": len(pool),
        "eligible_before_alignment_search": len(eligible_rows),
        "tau_separated_multisets_found": len(accepted),
        "selected_pairs": len(preliminary),
        "at_least_16_feasible": data["feasibility"]["at_least_16_independent_pairs_feasible"],
        "lambda_span": lambda_span,
        "min_mass_gap_ge_0_05": data["feasibility"]["secondary_gap_ge_0_05_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
