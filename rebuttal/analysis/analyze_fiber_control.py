"""Analyze the completed fiber-control run only after full provenance checks.

This is CPU-only. With an incomplete training artifact it writes progress-only
outputs and does not inspect event/onset values. It never launches training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = "rebuttal/results/fiber_design_geometry.json"
DEFAULT_TRAINING = "rebuttal/results/fiber_training.json"
OUTPUT_JSON = "fiber_analysis.json"
OUTPUT_MD = "fiber_analysis.md"
OUTPUT_CSV = "fiber_analysis.csv"
EXPECTED_RUNS = 64
EXPECTED_SEEDS = list(range(8))
RIDGE = 1e-8
WILSON_Z = 1.959963984540054

TASK_PAIRS = {
    "chain": ((0, 1), (1, 2), (2, 3)),
    "star": ((0, 1), (0, 2), (0, 3)),
}
HASHED_SOURCES = {
    "runner": "rebuttal/analysis/gates_batched_runner.py",
    "kernel": "rebuttal/analysis/batched_training.py",
    "chain_builder": "src/composition_task.py",
    "star_builder": "src/composition_task2.py",
    "training_config": "src/parity_task.py",
    "model_and_training": "src/train_grok.py",
    "onset_detector": "src/onset.py",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), raw


def _skip_ws(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _skip_json_value(text: str, pos: int) -> int:
    """Skip a JSON value without decoding its contents."""
    pos = _skip_ws(text, pos)
    if pos >= len(text):
        raise ValueError("unexpected end while skipping JSON value")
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
                if char != stack[-1]:
                    raise ValueError("malformed JSON while skipping value")
                stack.pop()
            i += 1
        if stack:
            raise ValueError("unclosed JSON value")
        return i
    if text[pos] == '"':
        _, end = json.JSONDecoder().raw_decode(text, pos)
        return end
    i = pos
    while i < len(text) and text[i] not in ",]}":
        i += 1
    return i


def _array_length_without_decoding(text: str, pos: int) -> tuple[int, int]:
    pos = _skip_ws(text, pos)
    if pos >= len(text) or text[pos] != "[":
        raise ValueError("records field is not a JSON array")
    pos = _skip_ws(text, pos + 1)
    count = 0
    if pos < len(text) and text[pos] == "]":
        return 0, pos + 1
    while pos < len(text):
        pos = _skip_json_value(text, pos)
        count += 1
        pos = _skip_ws(text, pos)
        if pos < len(text) and text[pos] == ",":
            pos = _skip_ws(text, pos + 1)
            continue
        if pos < len(text) and text[pos] == "]":
            return count, pos + 1
        raise ValueError("malformed JSON records array")
    raise ValueError("unclosed JSON records array")


def read_training_progress_only(path: Path) -> tuple[dict[str, Any], bytes]:
    """Read top-level status/hash fields and count records without decoding runs."""
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    decoder = json.JSONDecoder()
    pos = _skip_ws(text, 0)
    if pos >= len(text) or text[pos] != "{":
        raise ValueError("training artifact is not a JSON object")
    pos += 1
    wanted = {"status", "planned_runs", "completed_runs", "manifest_sha256",
              "implementation_sha256", "kernel_sha256", "python", "torch"}
    metadata: dict[str, Any] = {}
    record_count = None
    while pos < len(text):
        pos = _skip_ws(text, pos)
        if text[pos] == ",":
            pos = _skip_ws(text, pos + 1)
        if text[pos] == "}":
            break
        key, pos = decoder.raw_decode(text, pos)
        pos = _skip_ws(text, pos)
        if text[pos] != ":":
            raise ValueError("malformed top-level training JSON")
        pos = _skip_ws(text, pos + 1)
        if key == "records":
            record_count, pos = _array_length_without_decoding(text, pos)
        elif key in wanted:
            value, pos = decoder.raw_decode(text, pos)
            metadata[key] = value
        else:
            pos = _skip_json_value(text, pos)
    metadata["record_count"] = int(record_count or 0)
    return metadata, raw


def manifest_self_hash_ok(manifest: dict[str, Any]) -> tuple[bool, str | None, str | None]:
    saved = manifest.get("protocol_sha256_before_this_field")
    payload = dict(manifest)
    payload.pop("protocol_sha256_before_this_field", None)
    calculated = sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return bool(saved and saved == calculated), saved, calculated


def conjunction_geometry(task: str) -> dict[str, Any]:
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    phi = np.stack([bits[:, a] & bits[:, b] for a, b in TASK_PAIRS[task]], axis=1)
    phi_code = phi @ (1 << np.arange(3))
    fibers = [np.flatnonzero(phi_code == code).astype(int).tolist() for code in range(8)]
    signs = 1 - 2 * phi
    feature_rows = []
    for size in (1, 2, 3):
        for selected in combinations(range(3), size):
            feature_rows.append(np.prod(signs[:, list(selected)], axis=1))
    feature_rows = np.stack(feature_rows, axis=1).astype(np.float64) / np.sqrt(7.0)
    labels = np.mod(phi.sum(axis=1), 2).astype(int)
    return {"bits": bits, "phi": phi, "phi_code": phi_code, "fibers": fibers,
            "feature_rows": feature_rows, "labels": labels}


def coverage(counts: np.ndarray) -> float:
    p = counts.astype(np.float64) / float(counts.sum())
    positive = p > 0
    return float(np.exp(-np.sum(p[positive] * np.log(p[positive]))) / 16.0)


def gram_from_counts(counts: np.ndarray, feature_rows: np.ndarray) -> np.ndarray:
    p = counts.astype(np.float64) / float(counts.sum())
    return (feature_rows.T * p) @ feature_rows


def geometry_check(manifest: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    rows = manifest.get("task_designs", [])
    if len(rows) != 8:
        errors.append(f"manifest has {len(rows)} task_designs, expected 8")
    cids = [int(r.get("cid", -1)) for r in rows]
    if sorted(cids) != list(range(8)):
        errors.append("manifest cids are not globally unique 0..7")
    if manifest.get("init_seeds") != EXPECTED_SEEDS:
        errors.append("manifest init_seeds differ from 0..7")

    summaries: dict[str, Any] = {}
    for task in TASK_PAIRS:
        design = conjunction_geometry(task)
        task_rows = [r for r in rows if r.get("task") == task]
        if len(task_rows) != 4:
            errors.append(f"{task} has {len(task_rows)} design rows, expected 4")
        expected_ids = {f"{task}_fiber_pair_{pair_no}" for pair_no in (1, 2)}
        observed_ids = {str(r.get("pair_id")) for r in task_rows}
        if observed_ids != expected_ids:
            errors.append(f"{task} pair ids do not match the frozen two-pair design")
        if any(r.get("role") != "fiber_control" for r in task_rows):
            errors.append(f"{task} contains a row with the wrong role")
        if any(r.get("predicted_any_seed_event") is not None for r in task_rows):
            errors.append(f"{task} contains a non-null outcome prediction")
        expected_steps = 12000 if task == "chain" else 20000
        expected_wd = 0.01 if task == "chain" else 0.1
        if any(int(r.get("steps", -1)) != expected_steps or float(r.get("weight_decay", math.nan)) != expected_wd for r in task_rows):
            errors.append(f"{task} step budget or weight decay differs from the frozen task design")
        reference_gram = None
        label_counts_by_cid: dict[str, list[int]] = {}
        fiber_counts_by_cid: dict[str, list[int]] = {}
        rank_by_cid: dict[str, int] = {}
        arm_metrics = []
        for row in task_rows:
            cid = int(row["cid"])
            counts = np.asarray(row.get("counts", []), dtype=np.int64)
            if counts.shape != (16,) or int(counts.sum()) != 768 or int(counts.min()) < 2:
                errors.append(f"{task} cid={cid} has invalid counts (shape/sum/floor)")
                continue
            g = gram_from_counts(counts, design["feature_rows"])
            eig = np.linalg.eigvalsh((g + g.T) / 2)
            rank = int(np.linalg.matrix_rank(design["feature_rows"][counts > 0]))
            cov = coverage(counts)
            observed_fibers = [int(counts[members].sum()) if members else 0 for members in design["fibers"]]
            label_counts = np.bincount(design["labels"], weights=counts, minlength=2).astype(int).tolist()
            fiber_counts_by_cid[str(cid)] = observed_fibers
            label_counts_by_cid[str(cid)] = label_counts
            rank_by_cid[str(cid)] = rank
            if rank != 7 or int(row.get("rank", -1)) != 7:
                errors.append(f"{task} cid={cid} fails rank-7 check")
            if int(row.get("patterns_present", -1)) != 16:
                errors.append(f"{task} cid={cid} does not report all 16 input configurations")
            if not math.isclose(cov, float(row.get("coverage", math.nan)), rel_tol=0.0, abs_tol=1e-12):
                errors.append(f"{task} cid={cid} stored coverage differs from recomputation")
            cond = float(eig[0] + RIDGE)
            if not math.isclose(cond, float(row.get("conditioning", math.nan)), rel_tol=0.0, abs_tol=1e-12):
                errors.append(f"{task} cid={cid} stored conditioning differs from recomputation")
            stored_gram = np.asarray(row.get("gram", []), dtype=np.float64)
            if stored_gram.shape != (7, 7) or np.max(np.abs(g - stored_gram)) > 1e-14:
                errors.append(f"{task} cid={cid} stored Gram differs from recomputation")
            manifest_reference = np.asarray(manifest["topology_geometry"][task].get("reference_gram", []), dtype=np.float64)
            if manifest_reference.shape != (7, 7) or np.max(np.abs(g - manifest_reference)) > 1e-14:
                errors.append(f"{task} cid={cid} Gram differs from the topology reference Gram")
            stored_fibers = row.get("fiber_counts")
            expected_fibers = manifest["topology_geometry"][task]["uniform_input_fiber_totals"]
            if observed_fibers != expected_fibers or stored_fibers != expected_fibers:
                errors.append(f"{task} cid={cid} violates fixed uniform-input fiber aggregates")
            if reference_gram is None:
                reference_gram = g
            arm_metrics.append({"cid": cid, "arm": row.get("arm"), "pair_id": row.get("pair_id"),
                                "coverage": cov, "conditioning": cond, "rank": rank,
                                "trace": float(np.trace(g)),
                                "max_abs_gram_error_vs_first": float(np.max(np.abs(g - reference_gram))),
                                "fiber_counts": observed_fibers, "label_counts": label_counts})

        for pair_no in (1, 2):
            pair_id = f"{task}_fiber_pair_{pair_no}"
            hi = next((r for r in task_rows if r.get("pair_id") == pair_id and r.get("arm") == "high_coverage"), None)
            lo = next((r for r in task_rows if r.get("pair_id") == pair_id and r.get("arm") == "low_coverage"), None)
            if hi is None or lo is None:
                errors.append(f"{task} missing a high/low arm for {pair_id}")
                continue
            if not (float(hi["coverage"]) >= 0.93 and float(lo["coverage"]) <= 0.65):
                errors.append(f"{task} {pair_id} fails its coverage gates")
            if np.max(np.abs(np.asarray(hi["gram"]) - np.asarray(lo["gram"]))) > 1e-14:
                errors.append(f"{task} {pair_id} stored full Grams differ")
            if label_counts_by_cid.get(str(hi["cid"])) != label_counts_by_cid.get(str(lo["cid"])):
                errors.append(f"{task} {pair_id} label counts differ across arms")

        unique_labels = {tuple(v) for v in label_counts_by_cid.values()}
        summaries[task] = {
            "groups": arm_metrics,
            "fiber_sizes": manifest["topology_geometry"][task]["fiber_sizes"],
            "uniform_input_fiber_totals": manifest["topology_geometry"][task]["uniform_input_fiber_totals"],
            "label_counts_by_class_by_cid": label_counts_by_cid,
            "labels_invariant_across_all_groups": len(unique_labels) == 1,
            "label_counts_unique_values": [list(x) for x in sorted(unique_labels)],
            "rank_by_cid": rank_by_cid,
            "max_full_gram_difference_across_four_groups": max((m["max_abs_gram_error_vs_first"] for m in arm_metrics), default=None),
            "full_gram_invariant_within_1e-14": all(m["max_abs_gram_error_vs_first"] <= 1e-14 for m in arm_metrics),
        }
    return summaries, errors


def validate_geometry_source_hashes(manifest: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    checks: dict[str, Any] = {"old_30_banks": {}, "e3_geometry_manifests": {},
                              "new_vectors_unique_and_nonoverlapping": {}}
    exclusions = manifest.get("excluded_count_vectors", {})
    for task, info in exclusions.get("old_30_composition_banks", {}).items():
        bank = Path(info["path"].replace("\\", "/")).relative_to("results")
        path = ROOT / "supplementary/data" / bank
        current = sha256_file(path)
        matched = current == info.get("sha256")
        checks["old_30_banks"][task] = {"path": info["path"], "sha256_current": current,
                                        "sha256_matches_manifest": matched}
        if not matched:
            errors.append(f"old {task} geometry source SHA changed since design freeze")
    v2_thresholds: dict[str, set[float]] = {task: set() for task in TASK_PAIRS}
    for version, info in exclusions.get("e3_geometry_manifests", {}).items():
        path = ROOT / info["path"].replace("\\", "/")
        current = sha256_file(path)
        matched = current == info.get("sha256")
        checks["e3_geometry_manifests"][version] = {"path": info["path"], "sha256_current": current,
                                                    "sha256_matches_manifest": matched}
        if not matched:
            errors.append(f"E3 {version} geometry source SHA changed since design freeze")
        if version == "v2":
            data = json.loads(path.read_text(encoding="utf-8"))
            for row in data.get("task_designs", []):
                if row.get("task") in v2_thresholds:
                    v2_thresholds[row["task"]].add(float(row["conditioning_threshold"]))
    for task, values in v2_thresholds.items():
        if len(values) != 1:
            errors.append(f"E3 v2 no longer gives one exact conditioning threshold for {task}")
            continue
        expected = next(iter(values))
        task_rows = [row for row in manifest.get("task_designs", []) if row.get("task") == task]
        if any(float(row.get("conditioning_threshold", math.nan)) != expected for row in task_rows):
            errors.append(f"fiber-control {task} threshold differs from E3 v2")
    checks["new_vectors_unique_and_nonoverlapping"] = {
        "new_vector_count": exclusions.get("new_vectors_global_unique"),
        "intersection_with_frozen_vectors": exclusions.get("new_vectors_intersect_excluded"),
        "passes": exclusions.get("new_vectors_global_unique") == 8 and exclusions.get("new_vectors_intersect_excluded") == 0,
    }
    if not checks["new_vectors_unique_and_nonoverlapping"]["passes"]:
        errors.append("manifest novelty/exclusion check is not 8 globally unique new vectors with zero collisions")
    return checks, errors


def wilson_interval(events: int, n: int) -> tuple[float, float]:
    p = events / n
    z2 = WILSON_Z ** 2
    den = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / den
    half = WILSON_Z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def km_rmst(rows: list[dict[str, Any]], tau: int) -> float:
    observations: list[tuple[float, int]] = []
    for row in rows:
        if int(row["event"]) == 1:
            time = float(row["onset"])
            observations.append((min(time, float(tau)), int(time <= tau)))
        else:
            time = float(row["max_step"])
            observations.append((min(time, float(tau)), 0))
    times = sorted({time for time, _ in observations if time <= tau})
    survival = 1.0
    at_risk = len(observations)
    previous = 0.0
    area = 0.0
    for time in times:
        area += survival * (time - previous)
        events = sum(1 for t, event in observations if t == time and event == 1)
        censored = sum(1 for t, event in observations if t == time and event == 0)
        if at_risk and events:
            survival *= 1.0 - events / at_risk
        at_risk -= events + censored
        previous = time
    if previous < tau:
        area += survival * (tau - previous)
    return float(area)


def completion_errors(metadata: dict[str, Any]) -> list[str]:
    errors = []
    try:
        planned = int(metadata.get("planned_runs") or -1)
    except (TypeError, ValueError):
        planned = -1
    try:
        completed = int(metadata.get("completed_runs") or -1)
    except (TypeError, ValueError):
        completed = -1
    try:
        count = int(metadata.get("record_count") or 0)
    except (TypeError, ValueError):
        count = 0
    if metadata.get("status") != "complete":
        errors.append("runner status is not complete")
    if planned != EXPECTED_RUNS:
        errors.append(f"planned runs={planned}, expected {EXPECTED_RUNS}")
    if completed != EXPECTED_RUNS:
        errors.append(f"completed runs={completed}, expected {EXPECTED_RUNS}")
    if count != EXPECTED_RUNS:
        errors.append(f"record count={count}, expected {EXPECTED_RUNS}")
    return errors


def run_synthetic_self_check() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for tau in (12000, 20000):
        rows = [{"event": 0, "max_step": tau, "onset": None} for _ in range(8)]
        got = km_rmst(rows, tau)
        if got != float(tau):
            raise AssertionError(f"all-censored RMST boundary failed at tau={tau}: {got}")
        checks[f"all_censored_rmst_tau_{tau}"] = got
    # An observed event exactly at the budget boundary contributes a full tau of RMST.
    boundary = km_rmst([{"event": 1, "onset": 12000, "max_step": 12000}], 12000)
    if boundary != 12000.0:
        raise AssertionError(f"event-at-budget RMST boundary failed: {boundary}")
    checks["event_onset_at_budget_rmst"] = boundary
    ci0 = wilson_interval(0, 8)
    ci8 = wilson_interval(8, 8)
    if ci0[0] != 0.0 or ci8[1] != 1.0 or not math.isclose(ci0[1], 1.0 - ci8[0], abs_tol=1e-12):
        raise AssertionError("Wilson k=0/k=8 boundary check failed")
    checks["wilson_k0_of_8"] = list(ci0)
    checks["wilson_k8_of_8"] = list(ci8)
    full = {"status": "complete", "planned_runs": 64, "completed_runs": 64, "record_count": 64}
    missing_one = {"status": "complete", "planned_runs": 64, "completed_runs": 63, "record_count": 63}
    if completion_errors(full) or not completion_errors(missing_one):
        raise AssertionError("64-run completion gate failed synthetic missing-one check")
    checks["missing_one_record_blocks_analysis"] = True
    return checks


def incomplete_report(
    output_dir: Path,
    status: str,
    progress: dict[str, Any],
    validation: dict[str, Any],
    errors: list[str],
) -> None:
    payload = {
        "status": status,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "progress_only": True,
        "progress": progress,
        "provenance_checks": validation,
        "errors": errors,
        "note": "No event/onset summaries, confidence intervals, or pair contrasts were computed because completion/provenance checks have not passed.",
    }
    (output_dir / OUTPUT_JSON).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Fiber-control analysis progress",
        "",
        f"Status: `{status}`. This is progress-only; no event or onset outcomes were summarized.",
        "",
        f"Completed run rows: {progress.get('record_count')} / {progress.get('planned_runs')}; runner status: `{progress.get('runner_status')}`.",
        "",
        "The 64-run grid and manifest/source SHA checks must all pass before analysis. See `fiber_analysis.json` for check details.",
        "",
    ]
    if errors:
        lines += ["## Blocking checks", ""] + [f"- {error}" for error in errors] + [""]
    (output_dir / OUTPUT_MD).write_text("\n".join(lines), encoding="utf-8")
    with (output_dir / OUTPUT_CSV).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["status", "record_count", "completed_runs", "planned_runs", "runner_status"])
        writer.writeheader()
        writer.writerow({"status": status, **progress})


def validate_complete_run(
    manifest: dict[str, Any],
    manifest_raw: bytes,
    training: dict[str, Any],
    training_raw: bytes,
    manifest_path: Path,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    current_hashes = {name: sha256_file(ROOT / rel) for name, rel in HASHED_SOURCES.items()}
    geometry_source_checks, geometry_source_errors = validate_geometry_source_hashes(manifest)
    errors.extend(geometry_source_errors)
    raw_manifest_sha = sha256_bytes(manifest_raw)
    manifest_self_ok, manifest_self_saved, manifest_self_calculated = manifest_self_hash_ok(manifest)
    checks = {
        "training_artifact_sha256": sha256_bytes(training_raw),
        "manifest_path": str(manifest_path),
        "manifest_raw_sha256": raw_manifest_sha,
        "manifest_raw_sha_matches_training": training.get("manifest_sha256") == raw_manifest_sha,
        "manifest_self_hash_saved": manifest_self_saved,
        "manifest_self_hash_calculated": manifest_self_calculated,
        "manifest_self_hash_valid": manifest_self_ok,
        "runner_sha256_current": current_hashes["runner"],
        "runner_sha256_matches_training": training.get("implementation_sha256") == current_hashes["runner"],
        "kernel_sha256_current": current_hashes["kernel"],
        "kernel_sha256_matches_training": training.get("kernel_sha256") == current_hashes["kernel"],
        "current_source_sha256": {k: v for k, v in current_hashes.items() if k not in ("runner", "kernel")},
        "frozen_geometry_source_checks": geometry_source_checks,
        "non_runner_kernel_source_launch_sha_logged": False,
        "runner_status": training.get("status"),
        "planned_runs": training.get("planned_runs"),
        "completed_runs_field": training.get("completed_runs"),
        "record_count": int(training.get("record_count", 0)),
    }
    if not checks["manifest_raw_sha_matches_training"]:
        errors.append("raw manifest SHA does not match the run artifact's manifest_sha256")
    if not manifest_self_ok:
        errors.append("manifest protocol self-hash is invalid")
    if not checks["runner_sha256_matches_training"]:
        errors.append("current gates_batched_runner.py SHA does not match the training artifact")
    if not checks["kernel_sha256_matches_training"]:
        errors.append("current batched_training.py SHA does not match the training artifact")
    if training.get("status") != "complete":
        errors.append(f"runner status is {training.get('status')!r}, not 'complete'")
    if int(training.get("planned_runs") or -1) != EXPECTED_RUNS:
        errors.append(f"planned run count is {training.get('planned_runs')!r}, expected {EXPECTED_RUNS}")
    if int(training.get("completed_runs") or -1) != EXPECTED_RUNS:
        errors.append(f"completed_runs is {training.get('completed_runs')!r}, expected {EXPECTED_RUNS}")
    if checks["record_count"] != EXPECTED_RUNS:
        errors.append(f"run artifact has {checks['record_count']} rows, expected {EXPECTED_RUNS}")
    return checks, errors


def outcome_grid_errors(manifest: dict[str, Any], training: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    design_by_cid = {int(r["cid"]): r for r in manifest["task_designs"]}
    records = training.get("records", [])
    keys = [(int(r.get("cid", -1)), int(r.get("seed", -1))) for r in records]
    if len(keys) != len(set(keys)):
        errors.append("duplicate (cid, seed) run keys")
    expected = {(cid, seed) for cid in design_by_cid for seed in EXPECTED_SEEDS}
    if set(keys) != expected:
        errors.append("run rows do not equal the complete 8-group × 8-seed grid")
    rows_out: list[dict[str, Any]] = []
    group_fields = ("task", "role", "pair_id", "arm", "counts", "steps", "weight_decay", "conditioning", "coverage", "conditioning_threshold", "predicted_any_seed_event")
    for record in records:
        cid = int(record["cid"])
        seed = int(record["seed"])
        design = design_by_cid.get(cid)
        if design is None:
            errors.append(f"run row references unknown cid={cid}")
            continue
        for field in group_fields:
            if record.get(field) != design.get(field):
                errors.append(f"cid={cid}, seed={seed}: run field {field!r} differs from manifest")
        budget = int(record.get("budget", -1))
        steps = int(design["steps"])
        max_step = int(record.get("max_step", -1))
        if budget != steps:
            errors.append(f"cid={cid}, seed={seed}: budget differs from the design")
        event = int(record.get("event", -1))
        onset = record.get("onset")
        if event not in (0, 1):
            errors.append(f"cid={cid}, seed={seed}: event is not binary")
        if event == 1 and (onset is None or not (0 < float(onset) <= steps)):
            errors.append(f"cid={cid}, seed={seed}: invalid event onset")
        if event == 1 and not (float(onset) <= max_step <= steps):
            errors.append(f"cid={cid}, seed={seed}: event max_step does not contain the onset")
        if event == 0:
            if onset is not None:
                errors.append(f"cid={cid}, seed={seed}: censored row has a non-null onset")
            if max_step != steps:
                errors.append(f"cid={cid}, seed={seed}: censored row did not reach its task budget")
        rows_out.append({
            "task": design["task"], "pair_id": design["pair_id"], "cid": cid,
            "arm": design["arm"], "seed": seed, "event": event,
            "onset": float(onset) if onset is not None else None,
            "max_step": int(record["max_step"]), "budget": budget,
            "best_test_acc": float(record["best_test_acc"]),
            "coverage": float(design["coverage"]), "conditioning": float(design["conditioning"]),
            "weight_decay": float(design["weight_decay"]), "counts": list(design["counts"]),
        })
    rows_out.sort(key=lambda r: (r["task"], r["pair_id"], r["arm"], r["seed"]))
    return rows_out, errors


def summarize_outcomes(manifest: dict[str, Any], run_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    arm_summaries: list[dict[str, Any]] = []
    pair_summaries: list[dict[str, Any]] = []
    design_by_cid = {int(r["cid"]): r for r in manifest["task_designs"]}
    by_cid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        by_cid[row["cid"]].append(row)
    for design in manifest["task_designs"]:
        cid = int(design["cid"])
        rows = by_cid[cid]
        events = sum(int(r["event"]) for r in rows)
        n = len(rows)
        lo, hi = wilson_interval(events, n)
        budget = int(design["steps"])
        arm_summaries.append({
            "task": design["task"], "pair_id": design["pair_id"], "cid": cid,
            "arm": design["arm"], "n": n, "events": events, "censored": n - events,
            "event_rate": events / n, "wilson95": [lo, hi],
            "rmst_steps": km_rmst(rows, budget), "rmst_tau_steps": budget,
            "coverage": float(design["coverage"]), "conditioning": float(design["conditioning"]),
            "conditioning_threshold": float(design["conditioning_threshold"]),
            "weight_decay": float(design["weight_decay"]), "steps": budget,
        })
    arm_by_pair = {(r["task"], r["pair_id"], r["arm"]): r for r in arm_summaries}
    for task in TASK_PAIRS:
        for pair_no in (1, 2):
            pair_id = f"{task}_fiber_pair_{pair_no}"
            high = arm_by_pair[(task, pair_id, "high_coverage")]
            low = arm_by_pair[(task, pair_id, "low_coverage")]
            pair_summaries.append({
                "task": task, "pair_id": pair_id,
                "high_cid": high["cid"], "low_cid": low["cid"],
                "unit": "one high/low count-vector pair within topology; seeds are repeated fits within each arm",
                "high_event_k_of_n": f"{high['events']}/{high['n']}",
                "low_event_k_of_n": f"{low['events']}/{low['n']}",
                "high_event_rate": high["event_rate"], "low_event_rate": low["event_rate"],
                "event_rate_difference_high_minus_low": high["event_rate"] - low["event_rate"],
                "high_rmst_steps": high["rmst_steps"], "low_rmst_steps": low["rmst_steps"],
                "rmst_difference_steps_high_minus_low": high["rmst_steps"] - low["rmst_steps"],
                "rmst_tau_steps": high["rmst_tau_steps"],
                "high_wilson95": high["wilson95"], "low_wilson95": low["wilson95"],
                "coverage_high": high["coverage"], "coverage_low": low["coverage"],
                "conditioning_high": high["conditioning"], "conditioning_low": low["conditioning"],
            })
    return arm_summaries, pair_summaries


def render_complete_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Fiber-control analysis",
        "",
        "Status: complete. All run-grid, manifest, self-hash, runner, kernel, and geometry checks passed before outcome summaries were computed.",
        "",
        f"Raw manifest SHA-256: `{payload['provenance']['manifest_raw_sha256']}`. Training artifact SHA-256: `{payload['provenance']['training_artifact_sha256']}`.",
        "",
        "## Geometry invariance",
        "",
        "| Topology | Groups | Label counts invariant | Max full-Gram difference | Rank |",
        "|---|---:|---|---:|---:|",
    ]
    for task, result in payload["geometry_checks"].items():
        lines.append(f"| {task} | 4 | {result['labels_invariant_across_all_groups']} | "
                     f"{result['max_full_gram_difference_across_four_groups']:.3g} | "
                     f"{min(result['rank_by_cid'].values())}–{max(result['rank_by_cid'].values())} |")
    lines += [
        "",
        "## Arm summaries",
        "",
        "Wilson intervals are per arm (8 init seeds); RMST uses Kaplan–Meier through that topology's budget and retains right-censoring.",
        "",
        "| Task | Pair | Arm | Events | Event rate | Wilson 95% | RMST steps / τ | Coverage | Conditioning |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["arm_summaries"]:
        lines.append(f"| {row['task']} | {row['pair_id']} | {row['arm']} | {row['events']}/{row['n']} | "
                     f"{row['event_rate']:.3f} | [{row['wilson95'][0]:.3f}, {row['wilson95'][1]:.3f}] | "
                     f"{row['rmst_steps']:.1f}/{row['rmst_tau_steps']} | {row['coverage']:.4f} | {row['conditioning']:.8f} |")
    lines += [
        "",
        "## Prespecified high-minus-low pair contrasts",
        "",
        "| Task | Pair | Event rate difference | RMST difference (steps) | High events | Low events |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in payload["pair_summaries"]:
        lines.append(f"| {row['task']} | {row['pair_id']} | {row['event_rate_difference_high_minus_low']:+.3f} | "
                     f"{row['rmst_difference_steps_high_minus_low']:+.1f} | "
                     f"{row['high_event_k_of_n']} | {row['low_event_k_of_n']} |")
    lines += [
        "",
        "There are two count-vector pairs per topology. Seeds are nested/repeated fits within an arm; the 64 training runs are not 64 independent intervention units. All four pair contrasts are shown separately, with no pooled significance claim.",
        "",
        "Launch-time SHA checks cover the manifest, runner, and batched training kernel. The runner does not record launch-time hashes for the task builders, model/config, or onset helper; their current hashes are listed in JSON for provenance but are not represented as historical matches.",
        "",
    ]
    return "\n".join(lines)


def write_complete_outputs(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / OUTPUT_JSON).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / OUTPUT_MD).write_text(render_complete_markdown(payload), encoding="utf-8")
    columns = ["task", "pair_id", "cid", "arm", "seed", "event", "onset", "max_step", "budget",
               "best_test_acc", "coverage", "conditioning", "weight_decay", "counts_json",
               "arm_events", "arm_n", "arm_event_rate", "arm_wilson95_low", "arm_wilson95_high",
               "arm_rmst_steps", "pair_event_rate_difference_high_minus_low",
               "pair_rmst_difference_steps_high_minus_low"]
    arm = {(r["task"], r["pair_id"], r["arm"]): r for r in payload["arm_summaries"]}
    pair = {(r["task"], r["pair_id"]): r for r in payload["pair_summaries"]}
    with (output_dir / OUTPUT_CSV).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for run in payload["run_rows"]:
            a = arm[(run["task"], run["pair_id"], run["arm"])]
            p = pair[(run["task"], run["pair_id"])]
            writer.writerow({
                **{k: run[k] for k in ("task", "pair_id", "cid", "arm", "seed", "event", "onset", "max_step", "budget", "best_test_acc", "coverage", "conditioning", "weight_decay")},
                "counts_json": json.dumps(run["counts"], separators=(",", ":")),
                "arm_events": a["events"], "arm_n": a["n"], "arm_event_rate": a["event_rate"],
                "arm_wilson95_low": a["wilson95"][0], "arm_wilson95_high": a["wilson95"][1],
                "arm_rmst_steps": a["rmst_steps"],
                "pair_event_rate_difference_high_minus_low": p["event_rate_difference_high_minus_low"],
                "pair_rmst_difference_steps_high_minus_low": p["rmst_difference_steps_high_minus_low"],
            })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--training", default=DEFAULT_TRAINING)
    parser.add_argument("--output-dir", default="rebuttal/results")
    parser.add_argument("--self-check", action="store_true", help="run synthetic statistic/gate checks only")
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps({"self_check": "passed", "checks": run_synthetic_self_check()}, ensure_ascii=False))
        return
    manifest_path = ROOT / args.manifest
    training_path = ROOT / args.training
    output_dir = ROOT / args.output_dir

    manifest, manifest_raw = load_json(manifest_path)
    geometry_summaries, geometry_errors = geometry_check(manifest)
    try:
        training_meta, training_raw = read_training_progress_only(training_path)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, ValueError, IndexError) as exc:
        progress = {"record_count": 0, "planned_runs": EXPECTED_RUNS, "runner_status": "unavailable"}
        incomplete_report(output_dir, "progress_only_training_unavailable", progress,
                          {"manifest_raw_sha256": sha256_bytes(manifest_raw)},
                          [f"training artifact unavailable or incomplete JSON: {type(exc).__name__}", *geometry_errors])
        return

    record_count = int(training_meta.get("record_count", 0))
    progress = {"record_count": record_count,
                "planned_runs": training_meta.get("planned_runs", EXPECTED_RUNS),
                "completed_runs": training_meta.get("completed_runs", record_count),
                "runner_status": training_meta.get("status")}
    # Incomplete artifacts are progress-only; records were counted but not decoded.
    gate_meta = {**training_meta, "record_count": record_count}
    gate_errors = completion_errors(gate_meta)
    if gate_errors:
        validation = {"manifest_raw_sha256": sha256_bytes(manifest_raw),
                      "training_artifact_sha256": sha256_bytes(training_raw),
                      "manifest_sha256_matches_training": training_meta.get("manifest_sha256") == sha256_bytes(manifest_raw)}
        incomplete_report(output_dir, "progress_only_incomplete", progress, validation, [*geometry_errors, *gate_errors])
        return

    provenance, hash_errors = validate_complete_run(manifest, manifest_raw, training_meta, training_raw, manifest_path)
    validation_errors = geometry_errors + hash_errors
    if validation_errors:
        incomplete_report(output_dir, "progress_only_validation_failed", progress, provenance, validation_errors)
        return

    # Decode outcome fields only after all completion, source-hash, and geometry checks pass.
    try:
        training = json.loads(training_raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        incomplete_report(output_dir, "progress_only_record_decode_validation_failed", progress, provenance,
                          [f"full run artifact could not be decoded after provenance checks: {type(exc).__name__}"])
        return
    if len(training.get("records", [])) != EXPECTED_RUNS:
        incomplete_report(output_dir, "progress_only_record_decode_validation_failed", progress, provenance,
                          ["decoded record count differs from progress-only scan"])
        return
    run_rows, grid_errors = outcome_grid_errors(manifest, training)
    if grid_errors:
        incomplete_report(output_dir, "progress_only_run_grid_validation_failed", progress, provenance, grid_errors)
        return
    arm_summaries, pair_summaries = summarize_outcomes(manifest, run_rows)
    payload = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_scope": "CPU-only, completed 64-run fiber-control grid; no training or GPU execution",
        "provenance": provenance,
        "source_sha256_current": {name: sha256_file(ROOT / path) for name, path in HASHED_SOURCES.items()},
        "geometry_checks": geometry_summaries,
        "run_rows": run_rows,
        "arm_summaries": arm_summaries,
        "pair_summaries": pair_summaries,
        "inference_unit": "count-vector pair within topology (2 pairs per topology); 8 seeds are repeated fits per arm, not 8 intervention units",
        "rmst_method": "Kaplan-Meier restricted mean survival time through the task-specific budget; right-censored runs retained",
        "event_rate_interval_method": "two-sided 95% Wilson score interval for each arm's k/8",
        "source_sha_limitation": "The runner records launch-time hashes for the manifest, runner, and batched kernel. It does not record launch-time hashes for imported task builders, model/config, or onset helper; current hashes are listed but historical identity cannot be confirmed from the run artifact.",
    }
    write_complete_outputs(output_dir, payload)
    print(json.dumps({"status": "complete", "run_rows": len(run_rows),
                      "pair_contrasts": len(pair_summaries),
                      "outputs": [str(output_dir / x) for x in (OUTPUT_JSON, OUTPUT_MD, OUTPUT_CSV)]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
