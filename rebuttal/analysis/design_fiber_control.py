"""Freeze an exact same-generalizing-Gram / different-input-coverage control.

Geometry only: this script reads old composition count vectors (without decoding
their training-record arrays) and the frozen E3 v1/v2 geometry manifests. It
does not read training outcomes, launch training, or import torch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
N_PER_SIGNAL_CONFIG = 48
N_SIGNAL_CONFIGS = 16
TRAIN_SIZE = N_PER_SIGNAL_CONFIG * N_SIGNAL_CONFIGS
N_FEATURES = 7
RIDGE = 1e-8
SELECTION_SEED = 202610253
HIGH_COVERAGE_MIN = 0.93
LOW_COVERAGE_MAX = 0.65
COUNT_FLOOR = 2

TASK_PAIRS = {
    "chain": ((0, 1), (1, 2), (2, 3)),
    "star": ((0, 1), (0, 2), (0, 3)),
}
OLD_RESULT_PATHS = {
    "chain": "results/capstone_v3/capstone_v3.json",
    "star": "results/capstone_task2/capstone_task2.json",
}
E3_V1_PATH = "rebuttal/results/gates_design_geometry.json"
E3_V2_PATH = "rebuttal/results/gates_design_geometry_v2.json"


def _skip_ws(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _skip_json_value(text: str, pos: int) -> int:
    """Skip one JSON value without decoding it (used to bypass old run records)."""
    pos = _skip_ws(text, pos)
    if pos >= len(text):
        raise ValueError("Unexpected end while skipping JSON value")
    if text[pos] in "[{":
        stack = ["]" if text[pos] == "[" else "}"]
        in_string = False
        escaped = False
        i = pos + 1
        while i < len(text) and stack:
            char = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "[":
                stack.append("]")
            elif char == "{":
                stack.append("}")
            elif char in "]}":
                if not stack or char != stack[-1]:
                    raise ValueError("Malformed nested JSON while skipping value")
                stack.pop()
            i += 1
        if stack:
            raise ValueError("Unclosed JSON value")
        return i
    if text[pos] == '"':
        _, end = json.JSONDecoder().raw_decode(text, pos)
        return end
    i = pos
    while i < len(text) and text[i] not in ",}":
        i += 1
    return i


def top_level_field_only(path: Path, key_wanted: str) -> Any:
    """Decode one top-level JSON field; skip all other field values as raw text."""
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    pos = _skip_ws(text, 0)
    if pos >= len(text) or text[pos] != "{":
        raise ValueError(f"Expected top-level JSON object: {path}")
    pos += 1
    while True:
        pos = _skip_ws(text, pos)
        if pos < len(text) and text[pos] == ",":
            pos = _skip_ws(text, pos + 1)
        if pos < len(text) and text[pos] == "}":
            break
        key, pos = decoder.raw_decode(text, pos)
        pos = _skip_ws(text, pos)
        if pos >= len(text) or text[pos] != ":":
            raise ValueError(f"Malformed top-level JSON object: {path}")
        pos = _skip_ws(text, pos + 1)
        if key == key_wanted:
            value, _ = decoder.raw_decode(text, pos)
            return value
        pos = _skip_json_value(text, pos)
    raise KeyError(f"Top-level field {key_wanted!r} absent from {path}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_old_composition_counts(task: str) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    path = ROOT / OLD_RESULT_PATHS[task]
    compositions = top_level_field_only(path, "compositions")
    vectors = [tuple(int(x) for x in row["counts"]) for row in compositions]
    if any(len(vector) != N_SIGNAL_CONFIGS for vector in vectors):
        raise ValueError(f"Unexpected count-vector dimension in {path}")
    return vectors, {"path": OLD_RESULT_PATHS[task], "sha256": sha256(path),
                     "composition_count": len(vectors), "fields_read": "compositions[].counts"}


def signal_bits() -> np.ndarray:
    return (np.arange(N_SIGNAL_CONFIGS)[:, None] >> np.arange(4)) & 1


def feature_rows(phi: np.ndarray) -> np.ndarray:
    signs = 1 - 2 * phi
    rows = []
    for size in (1, 2, 3):
        for selected in combinations(range(3), size):
            rows.append(np.prod(signs[:, list(selected)], axis=1))
    matrix = np.stack(rows, axis=1).astype(np.float64)
    return matrix / np.sqrt(N_FEATURES)


def make_topology_geometry(task: str) -> dict[str, Any]:
    bits = signal_bits()
    pairs = TASK_PAIRS[task]
    phi = np.stack([bits[:, a] & bits[:, b] for a, b in pairs], axis=1)
    phi_codes = phi @ (1 << np.arange(3))
    fibers = [np.flatnonzero(phi_codes == code).astype(int).tolist() for code in range(8)]
    rows = feature_rows(phi)
    fiber_totals = [N_PER_SIGNAL_CONFIG * len(members) for members in fibers]
    reference = np.zeros((N_FEATURES, N_FEATURES), dtype=np.float64)
    for members, total in zip(fibers, fiber_totals, strict=True):
        if not members:
            continue
        row = rows[members[0]]
        reference += (total / TRAIN_SIZE) * np.outer(row, row)
    return {"task": task, "conjunction_pairs": [list(pair) for pair in pairs],
            "signal_bits_by_code": bits.tolist(), "phi_bits_by_signal_code": phi.tolist(),
            "phi_code_by_signal_code": [int(x) for x in phi_codes],
            "fibers": fibers, "fiber_sizes": [len(members) for members in fibers],
            "uniform_input_fiber_totals": fiber_totals,
            "feature_rows": rows, "reference_gram": reference,
            "reference_trace": float(np.trace(reference)),
            "reference_rank": int(np.linalg.matrix_rank(rows)),
            "reference_lambda_min": float(np.linalg.eigvalsh(reference)[0]),
            "reference_conditioning": float(np.linalg.eigvalsh(reference)[0] + RIDGE)}


def input_coverage(counts: np.ndarray) -> float:
    probs = counts.astype(np.float64) / float(counts.sum())
    positive = probs > 0
    entropy = -float(np.sum(probs[positive] * np.log(probs[positive])))
    return float(np.exp(entropy) / N_SIGNAL_CONFIGS)


def count_gram(counts: np.ndarray, rows: np.ndarray) -> np.ndarray:
    probs = counts.astype(np.float64) / float(counts.sum())
    return (rows.T * probs) @ rows


def aggregate_fibers(counts: np.ndarray, fibers: list[list[int]]) -> list[int]:
    return [int(counts[members].sum()) if members else 0 for members in fibers]


def make_high_candidate(rng: np.random.Generator, fibers: list[list[int]], used: set[tuple[int, ...]]) -> np.ndarray:
    for _ in range(10000):
        counts = np.full(N_SIGNAL_CONFIGS, N_PER_SIGNAL_CONFIG, dtype=np.int64)
        for members in fibers:
            if len(members) < 2:
                continue
            donor, receiver = rng.choice(members, size=2, replace=False)
            counts[int(donor)] -= 1
            counts[int(receiver)] += 1
        key = tuple(int(x) for x in counts)
        if (key not in used and counts.min() >= COUNT_FLOOR
                and np.max(np.abs(counts - N_PER_SIGNAL_CONFIG)) <= 1
                and input_coverage(counts) >= HIGH_COVERAGE_MIN):
            used.add(key)
            return counts
    raise RuntimeError("Could not find an admissible near-uniform high-coverage vector")


def make_low_pair(
    rng: np.random.Generator,
    fibers: list[list[int]],
    used: set[tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray, dict[str, list[int]]]:
    for _ in range(10000):
        reps_a: dict[str, int] = {}
        reps_b: dict[str, int] = {}
        for code, members in enumerate(fibers):
            if len(members) < 2:
                continue
            permuted = [int(x) for x in rng.permutation(members)]
            reps_a[str(code)] = permuted[0]
            reps_b[str(code)] = permuted[1]
        candidates = []
        for reps in (reps_a, reps_b):
            counts = np.full(N_SIGNAL_CONFIGS, COUNT_FLOOR, dtype=np.int64)
            for code, members in enumerate(fibers):
                if not members:
                    continue
                total = N_PER_SIGNAL_CONFIG * len(members)
                if len(members) == 1:
                    counts[members[0]] = total
                else:
                    rep = reps[str(code)]
                    counts[rep] += total - COUNT_FLOOR * len(members)
            candidates.append(counts)
        a, b = candidates
        keys = [tuple(int(x) for x in row) for row in candidates]
        if (keys[0] != keys[1] and all(key not in used for key in keys)
                and all(row.min() >= COUNT_FLOOR for row in candidates)
                and all(input_coverage(row) <= LOW_COVERAGE_MAX for row in candidates)):
            used.update(keys)
            return a, b, {"pair_1_representative_signal_config_by_phi_code": reps_a,
                          "pair_2_representative_signal_config_by_phi_code": reps_b}
    raise RuntimeError("Could not find an admissible low-coverage representative pair")


def read_e3_geometry() -> tuple[set[tuple[int, ...]], dict[str, float], dict[str, Any]]:
    all_vectors: set[tuple[int, ...]] = set()
    v2_thresholds: dict[str, set[float]] = {task: set() for task in TASK_PAIRS}
    provenance: dict[str, Any] = {}
    for version, rel in (("v1", E3_V1_PATH), ("v2", E3_V2_PATH)):
        path = ROOT / rel
        data = json.loads(path.read_text(encoding="utf-8"))
        designs = data["task_designs"]
        task_counts: dict[str, int] = {}
        for design in designs:
            vector = tuple(int(x) for x in design["counts"])
            if len(vector) != N_SIGNAL_CONFIGS:
                raise ValueError(f"Unexpected E3 count-vector dimension in {rel}")
            all_vectors.add(vector)
            task = str(design["task"])
            task_counts[task] = task_counts.get(task, 0) + 1
            if version == "v2":
                v2_thresholds[task].add(float(design["conditioning_threshold"]))
        provenance[version] = {"path": rel, "sha256": sha256(path),
                               "geometry_design_count": len(designs),
                               "counts_by_task": task_counts,
                               "fields_used": ["task_designs[].task", "task_designs[].counts"] +
                                  (["task_designs[].conditioning_threshold"] if version == "v2" else [])}
    thresholds = {}
    for task, vals in v2_thresholds.items():
        if len(vals) != 1:
            raise ValueError(f"E3v2 has inconsistent conditioning thresholds for {task}: {vals}")
        thresholds[task] = next(iter(vals))
    return all_vectors, thresholds, provenance


def build_manifest() -> dict[str, Any]:
    old_vectors: set[tuple[int, ...]] = set()
    old_provenance: dict[str, Any] = {}
    for task in TASK_PAIRS:
        vectors, info = read_old_composition_counts(task)
        if len(vectors) != 30:
            raise ValueError(f"Expected the frozen 30-composition bank for {task}; found {len(vectors)}")
        old_vectors.update(vectors)
        old_provenance[task] = info

    e3_vectors, thresholds, e3_provenance = read_e3_geometry()
    excluded = old_vectors | e3_vectors
    used = set(excluded)
    rng = np.random.default_rng(SELECTION_SEED)

    topology = {task: make_topology_geometry(task) for task in TASK_PAIRS}
    task_designs: list[dict[str, Any]] = []
    pair_construction: dict[str, Any] = {}
    next_cid = 0

    for task in TASK_PAIRS:
        geom = topology[task]
        low_a, low_b, reps = make_low_pair(rng, geom["fibers"], used)
        lows = {1: low_a, 2: low_b}
        pair_construction[task] = {"low_fiber_representatives": reps, "pair_ids": []}
        for pair_no in (1, 2):
            high = make_high_candidate(rng, geom["fibers"], used)
            low = lows[pair_no]
            pair_id = f"{task}_fiber_pair_{pair_no}"
            pair_construction[task]["pair_ids"].append(pair_id)
            for arm, counts in (("high_coverage", high), ("low_coverage", low)):
                c = np.asarray(counts, dtype=np.int64)
                fiber_counts = aggregate_fibers(c, geom["fibers"])
                gram = count_gram(c, geom["feature_rows"])
                eig = np.linalg.eigvalsh((gram + gram.T) / 2.0)
                rank = int(np.linalg.matrix_rank(geom["feature_rows"][c > 0]))
                coverage = input_coverage(c)
                if c.sum() != TRAIN_SIZE or c.min() < COUNT_FLOOR or rank != 7:
                    raise ValueError(f"Count/floor/rank invariant failed for {task} {pair_id} {arm}")
                if fiber_counts != geom["uniform_input_fiber_totals"]:
                    raise ValueError(f"Fiber aggregate changed for {task} {pair_id} {arm}")
                if np.max(np.abs(gram - geom["reference_gram"])) > 1e-14:
                    raise ValueError(f"Full Gram changed for {task} {pair_id} {arm}")
                if arm == "high_coverage" and coverage < HIGH_COVERAGE_MIN:
                    raise ValueError(f"High coverage gate failed for {task} {pair_id}")
                if arm == "low_coverage" and coverage > LOW_COVERAGE_MAX:
                    raise ValueError(f"Low coverage gate failed for {task} {pair_id}")
                row = {
                    "cid": next_cid,
                    "task": task,
                    "role": "fiber_control",
                    "pair_id": pair_id,
                    "arm": arm,
                    "counts": [int(x) for x in c],
                    "conditioning": float(eig[0] + RIDGE),
                    "coverage": float(coverage),
                    "rank": rank,
                    "patterns_present": int(np.count_nonzero(c)),
                    "conditioning_threshold": float(thresholds[task]),
                    "predicted_any_seed_event": None,
                    "steps": 12000 if task == "chain" else 20000,
                    "weight_decay": 0.01 if task == "chain" else 0.1,
                    "fiber_counts": fiber_counts,
                    "gram": gram.tolist(),
                    "trace": float(np.trace(gram)),
                    "lambda_min_unregularized": float(eig[0]),
                    "gram_max_abs_error_vs_fiber_reference": float(np.max(np.abs(gram - geom["reference_gram"]))),
                    "gram_frobenius_error_vs_fiber_reference": float(np.linalg.norm(gram - geom["reference_gram"], ord="fro")),
                    "max_abs_count_deviation_from_uniform_48": int(np.max(np.abs(c - N_PER_SIGNAL_CONFIG))),
                }
                task_designs.append(row)
                next_cid += 1

    # Confirm all new vectors are novel globally, not only within topology.
    new_vectors = [tuple(row["counts"]) for row in task_designs]
    if len(new_vectors) != len(set(new_vectors)):
        raise ValueError("New count vectors are not globally unique")
    if set(new_vectors) & excluded:
        raise ValueError("At least one new count vector duplicates a frozen old/E3 vector")

    pair_checks = []
    for task in TASK_PAIRS:
        rows = [row for row in task_designs if row["task"] == task]
        task_grams = [np.asarray(row["gram"], dtype=np.float64) for row in rows]
        max_error = max(float(np.max(np.abs(g - task_grams[0]))) for g in task_grams)
        for pair_no in (1, 2):
            pair_id = f"{task}_fiber_pair_{pair_no}"
            hi = next(row for row in rows if row["pair_id"] == pair_id and row["arm"] == "high_coverage")
            lo = next(row for row in rows if row["pair_id"] == pair_id and row["arm"] == "low_coverage")
            pair_gram_difference = np.asarray(hi["gram"]) - np.asarray(lo["gram"])
            pair_checks.append(
                {"task": task, "pair_id": pair_id,
                 "high_cid": hi["cid"], "low_cid": lo["cid"],
                 "max_abs_full_gram_difference": float(np.max(np.abs(pair_gram_difference)))},
            )
        topology[task]["all_four_groups_same_full_gram_max_abs_error"] = max_error
        topology[task]["all_four_groups_same_full_gram_within_1e-14"] = max_error <= 1e-14

    for task, geom in topology.items():
        geom.pop("feature_rows")
        geom["reference_gram"] = geom["reference_gram"].tolist()
        geom["proof"] = (
            "For each conjunction pattern z, the 7-column feature row Phi(z) is constant on its input-config fiber F_z. "
            "G(c)=sum_z [sum_{x in F_z} c_x/N] Phi(z) Phi(z)^T. Holding each fiber aggregate "
            "sum_{x in F_z} c_x equal to 48*|F_z| therefore preserves every entry of the full Gram exactly, "
            "while redistributing counts inside fibers changes entropy over the 16 original input configurations."
        )

    old_counts_by_task = {task: old_provenance[task]["composition_count"] for task in TASK_PAIRS}
    protocol: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "frozen_geometry_before_fiber_control_training",
        "selection_uses": "only count-vector geometry, coverage, exact fiber aggregates, full Gram/rank, and novelty checks; no E2/E3 partial outcomes read",
        "selection_seed": SELECTION_SEED,
        "primary_endpoint": "within each topology and pair, high_coverage minus low_coverage 8-seed event-rate difference; retain all four pair contrasts",
        "secondary_endpoints": [
            "within each topology and pair, high_coverage minus low_coverage RMST difference through that task's training budget, retaining right censoring",
            "report all pair-level contrasts separately by topology; do not treat 64 seed runs as independent intervention units",
        ],
        "normalization": "For each row, the seven nonempty products of the three +/-1 conjunction features are divided by sqrt(7); G=M.T@M/N. Signal-input coverage is exp(H(counts/N))/16.",
        "fiber_control": {
            "n_signal_configurations": N_SIGNAL_CONFIGS,
            "uniform_input_count_per_configuration": N_PER_SIGNAL_CONFIG,
            "train_size": TRAIN_SIZE,
            "coverage_high_minimum": HIGH_COVERAGE_MIN,
            "coverage_low_maximum": LOW_COVERAGE_MAX,
            "positive_count_floor": COUNT_FLOOR,
            "pair_count_per_topology": 2,
            "groups": 8,
            "runs": 64,
            "pair_level_inference_unit": "one high/low count-vector pair within a topology; 2 pairs per topology",
            "geometric_pair_checks": pair_checks,
            "low_representatives": pair_construction,
        },
        "excluded_count_vectors": {
            "old_30_composition_banks": old_provenance,
            "e3_geometry_manifests": e3_provenance,
            "old_bank_count_by_task": old_counts_by_task,
            "unique_old_count_vectors_global": len(old_vectors),
            "unique_e3_v1_v2_count_vectors_global": len(e3_vectors),
            "unique_excluded_vectors_global": len(excluded),
            "new_vectors_global_unique": len(new_vectors),
            "new_vectors_intersect_excluded": 0,
        },
        "topology_geometry": topology,
        "task_designs": task_designs,
        "init_seeds": list(range(8)),
        "training": {"n_bits": 20, "train_size": 768, "test_size": 2048,
                     "width": 256, "depth": 2, "lr": 0.001, "eval_every": 200,
                     "onset_threshold": 0.95, "onset_window": 3},
        "runner_compatibility": {
            "runner": "rebuttal/analysis/gates_batched_runner.py",
            "required_group_fields_present": ["cid", "task", "counts", "conditioning", "coverage", "steps", "weight_decay", "role", "pair_id", "arm", "predicted_any_seed_event", "conditioning_threshold"],
            "suggested_command": "python rebuttal/analysis/gates_batched_runner.py --manifest rebuttal/results/fiber_design_geometry.json --output rebuttal/results/fiber_training.json --seed-batch-size 8 --max-groups 0",
            "note": "Use a separate output file; the runner's default output is the existing gates_training.json. No runner or existing manifest is changed by this design task.",
        },
        "input_geometry_sources": {
            "chain": "src/composition_task.py:17-21,26-54,58-79",
            "star": "src/composition_task2.py:17-23,28-51,55-75",
            "e3_v1": E3_V1_PATH,
            "e3_v2": E3_V2_PATH,
        },
    }
    protocol["protocol_sha256_before_this_field"] = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return protocol


def render_report(manifest: dict[str, Any]) -> str:
    lines = [
        "# Fiber-control geometry design (CPU only)",
        "",
        "This is a pre-training geometry manifest. Candidate selection uses only count vectors, fibers, coverage, Gram matrices, rank, and exclusion checks. No E2/E3 partial training outcomes were read; no training, mode capture, or probe was run.",
        "",
        "## Construction",
        "",
        "There are 16 four-bit signal configurations, each with 48 rows (N=768). For topology t, let Phi_t(x) be the three conjunction bits. Every 7-column normalized feature row is a function only of Phi_t(x). The fibers F_z={x:Phi_t(x)=z} therefore partition raw input configurations by identical generalizing feature row and label.",
        "",
        "The uniform-input aggregate for each fiber is fixed at 48|F_z|. The Gram is",
        "",
        "`G(c) = Σ_z [Σ_{x∈F_z} c_x / 768] Φ(z)Φ(z)^T`.",
        "",
        "Thus preserving all fiber totals preserves every entry of the full 7×7 Gram, not just its minimum eigenvalue. Redistributing counts within fibers changes entropy over the 16 raw signal configurations while keeping labels and the empirical generalizing-feature distribution fixed.",
        "",
        "| Topology | Fiber sizes for conjunction codes 0..7 | Fixed fiber totals | Gram trace | rank | λmin + 1e−8 | E3v2 threshold |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    thresholds = {task: rows[0]["conditioning_threshold"] for task in TASK_PAIRS
                  for rows in [[r for r in manifest["task_designs"] if r["task"] == task]]}
    for task in TASK_PAIRS:
        geom = manifest["topology_geometry"][task]
        lines.append(
            f"| {task} | `{geom['fiber_sizes']}` | `{geom['uniform_input_fiber_totals']}` | "
            f"{geom['reference_trace']:.12f} | {geom['reference_rank']} | "
            f"{geom['reference_conditioning']:.12f} | {thresholds[task]:.12g} |"
        )
    lines += [
        "",
        "## Frozen groups",
        "",
        "| cid | Task | Pair | Arm | Coverage | Minimum count | Conditioning | Rank | Max Gram error vs fiber reference |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in manifest["task_designs"]:
        lines.append(
            f"| {row['cid']} | {row['task']} | {row['pair_id']} | {row['arm']} | "
            f"{row['coverage']:.6f} | {min(row['counts'])} | {row['conditioning']:.12f} | "
            f"{row['rank']} | {row['gram_max_abs_error_vs_fiber_reference']:.3g} |"
        )
    excluded = manifest["excluded_count_vectors"]
    lines += [
        "",
        f"All 8 vectors have 16 positive counts (floor 2), sum 768, rank 7, and satisfy the requested coverage gates. All four groups within each topology have the same full Gram to numerical max-absolute error ≤ `1e-14`; each high/low pair is exact at the fiber-count level. New vectors are globally unique and have zero overlap with the old 30-composition banks and E3 v1/v2 vectors ({excluded['new_vectors_intersect_excluded']} collisions).",
        "",
        "High arms start from 48 per raw configuration and make only ±1 transfers inside non-singleton fibers. Low arms put all but the floor-2 counts on one representative per non-singleton fiber; the second pair uses different representatives. The JSON records every representative, count vector, fiber map/totals, full Gram, eigenvalues, coverage, threshold, and numerical error.",
        "",
        "## Execution and estimands",
        "",
        "Manifest schema matches `gates_batched_runner.py`: unique global cids 0–7; 8 init seeds; chain uses 12,000 steps and wd 0.01; star uses 20,000 steps and wd 0.1. Each group has `role=fiber_control`, a pair id and high/low arm, `predicted_any_seed_event=null`, and the exact per-topology conditioning threshold frozen in E3 v2.",
        "",
        "The primary contrast is high-coverage minus low-coverage event rate within each topology × pair (denominator 8 per arm). The secondary contrast is the corresponding right-censoring-aware RMST difference through that task's budget. Report all four pair contrasts separately; the intervention unit is the count-vector pair, so there are two pairs per topology, not 64 independent intervention units. No outcomes are present in this file.",
        "",
        "For a later run, pass a separate output path so the existing `gates_training.json` is not reused:",
        "",
        "```powershell",
        "conda activate all-in-rag",
        manifest["runner_compatibility"]["suggested_command"],
        "```",
        "",
        f"Geometry-selection seed: `{manifest['selection_seed']}`. Manifest SHA-256 (excluding its self-hash field): `{manifest['protocol_sha256_before_this_field']}`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", default="rebuttal/results/fiber_design_geometry.json")
    parser.add_argument("--output-md", default="rebuttal/results/fiber_design_geometry.md")
    args = parser.parse_args()
    json_path = ROOT / args.output_json
    md_path = ROOT / args.output_md
    if json_path.exists() or md_path.exists():
        raise FileExistsError("Refusing to overwrite a pre-existing fiber-control design artifact")
    manifest = build_manifest()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_report(manifest), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(md_path),
                      "groups": len(manifest["task_designs"]), "planned_runs": len(manifest["task_designs"]) * len(manifest["init_seeds"]),
                      "manifest_sha256": manifest["protocol_sha256_before_this_field"],
                      "excluded_vector_overlap": manifest["excluded_count_vectors"]["new_vectors_intersect_excluded"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
