"""Analyze complete frozen E2/E1-output-mode/E3 follow-up records.

No training or GPU code is imported. Default component=all requires both
manifest-linked grids; component=e2 or component=e3 requires only that grid.
An incomplete requested component produces progress metadata only.
"""
from __future__ import annotations

import argparse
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

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "2"

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "rebuttal/results"
DEFAULT_E2 = RESULTS / "paired_training.json"
DEFAULT_E3 = RESULTS / "gates_training.json"
DEFAULT_E2_MANIFEST = RESULTS / "paired_design_geometry.json"
PROGRESS_JSON = RESULTS / "followup_analysis_progress.json"
RESULT_JSON = RESULTS / "followup_analysis_results.json"
REPORT_MD = RESULTS / "followup_analysis_report.md"
E2_CSV = RESULTS / "followup_analysis_e2_pairs.csv"
E1_CSV = RESULTS / "followup_analysis_e1_dynamic.csv"
E1_MODES_CSV = RESULTS / "followup_analysis_e1_modes.csv"
E3_CSV = RESULTS / "followup_analysis_e3_compositions.csv"
E2_PROGRESS_JSON = RESULTS / "followup_analysis_e2_progress.json"
E2_PROGRESS_MD = RESULTS / "followup_analysis_e2_progress.md"
E2_COMPLETE_JSON = RESULTS / "followup_analysis_e2_complete.json"
E2_COMPLETE_MD = RESULTS / "followup_analysis_e2_complete.md"
E2_COMPLETE_PAIRS_CSV = RESULTS / "followup_analysis_e2_complete_pairs.csv"
E2_COMPLETE_DYNAMIC_CSV = RESULTS / "followup_analysis_e2_complete_e1_dynamic.csv"
E2_COMPLETE_MODES_CSV = RESULTS / "followup_analysis_e2_complete_e1_modes.csv"
E3_PROGRESS_JSON = RESULTS / "followup_analysis_e3_progress.json"
E3_PROGRESS_MD = RESULTS / "followup_analysis_e3_progress.md"
E3_COMPLETE_JSON = RESULTS / "followup_analysis_e3_complete.json"
E3_COMPLETE_MD = RESULTS / "followup_analysis_e3_complete.md"
E3_COMPLETE_CSV = RESULTS / "followup_analysis_e3_complete_compositions.csv"
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261025
MODE_ATOL = 1e-10
MODE_RTOL = 1e-7
WILSON_Z_95 = 1.959963984540054


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, "missing"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"unreadable: {type(exc).__name__}: {exc}"
    return (data, None) if isinstance(data, dict) else (None, "unreadable: JSON root is not an object")


def resolve_path(value: str | Path, relative_to: Path = ROOT) -> Path:
    p = Path(value)
    return p if p.is_absolute() else relative_to / p


def read_manifest(training: dict[str, Any], explicit: str | None = None,
                  fallback: Path | None = None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    raw = explicit or training.get("manifest") or training.get("manifest_path")
    if raw:
        path = resolve_path(str(raw))
    elif fallback is not None:
        path, raw = fallback, str(fallback)
    else:
        return None, {"path": None, "state": "missing_manifest_pointer"}
    expected = training.get("manifest_sha256") or training.get("manifest_hash")
    if not path.is_file():
        return None, {"path": str(path), "state": "manifest_file_missing", "expected_sha256": expected}
    actual = sha256(path)
    manifest, err = safe_json(path)
    state = "ok"
    if err:
        state = "invalid"
    elif expected and actual.lower() != str(expected).lower():
        state = "sha256_mismatch"
    return manifest, {"path": str(path), "state": state, "expected_sha256": expected,
                      "actual_sha256": actual, "error": err}


def safe_key(fn, row):
    try:
        return fn(row)
    except (TypeError, ValueError, KeyError):
        return None


def optional_int(value: Any, default: int | None = None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def final_grid_ready(e2: dict[str, Any], e3: dict[str, Any]) -> bool:
    return bool(e2.get("complete") and e3.get("complete"))


def component_ready(component: str, e2: dict[str, Any] | None,
                    e3: dict[str, Any] | None) -> bool:
    if component == "e2":
        return bool(e2 and e2.get("complete"))
    if component == "e3":
        return bool(e3 and e3.get("complete"))
    if component == "all":
        return final_grid_ready(e2 or {}, e3 or {})
    raise ValueError(f"unknown component: {component}")


def check_grid(records: list[dict[str, Any]], expected: set[tuple[Any, ...]], key_fn) -> dict[str, Any]:
    seen: Counter[tuple[Any, ...]] = Counter()
    invalid = 0
    for row in records:
        key = safe_key(key_fn, row)
        if key is None:
            invalid += 1
        else:
            seen[key] += 1
    actual = set(seen)
    missing, unexpected = expected - actual, actual - expected
    duplicates = [list(k) for k, n in seen.items() if n > 1]
    return {
        "expected_count": len(expected), "record_count": len(records),
        "unique_key_count": len(actual), "missing_count": len(missing),
        "missing_keys": [list(k) for k in sorted(missing, key=repr)],
        "unexpected_keys": [list(k) for k in sorted(unexpected, key=repr)],
        "duplicate_keys": duplicates, "invalid_key_count": invalid,
        "complete": not missing and not unexpected and not duplicates and invalid == 0,
    }


def capture_seeds(raw: Any) -> set[int]:
    try:
        if isinstance(raw, str):
            return {int(x.strip()) for x in raw.split(",") if x.strip()}
        if isinstance(raw, list):
            return {int(x) for x in raw}
    except (TypeError, ValueError):
        return set()
    return set()


def event_onset(row: dict[str, Any]) -> tuple[int | None, float | None]:
    try:
        event = int(row["event"])
        onset = None if row.get("onset") is None else float(row["onset"])
    except (KeyError, TypeError, ValueError):
        return None, None
    return (event, onset) if event in (0, 1) else (None, onset)


def validate_record(row: dict[str, Any], expected_budget: int | None,
                    require_modes: bool = False) -> list[str]:
    issues: list[str] = []
    event, onset = event_onset(row)
    if event is None:
        issues.append("event must be binary")
    elif (event == 1) != (onset is not None):
        issues.append("event/onset inconsistent")
    try:
        budget = int(row["budget"])
    except (KeyError, TypeError, ValueError):
        budget = None
        issues.append("budget missing or invalid")
    if expected_budget is not None and budget is not None and budget != int(expected_budget):
        issues.append("budget differs from manifest")
    history = row.get("history")
    if not isinstance(history, dict):
        issues.append("history missing")
        steps = []
    else:
        raw_steps = history.get("eval_steps") or history.get("steps")
        try:
            steps = [int(x) for x in raw_steps]
        except (TypeError, ValueError):
            steps = []
            issues.append("history eval steps missing or invalid")
        if steps and (steps != sorted(steps) or len(steps) != len(set(steps))):
            issues.append("history eval steps are not strictly increasing")
        if steps and isinstance(history.get("test_acc"), list) and len(history["test_acc"]) != len(steps):
            issues.append("history/test_acc lengths disagree")
    try:
        max_step = int(row.get("max_step", steps[-1] if steps else -1))
    except (TypeError, ValueError):
        max_step = -1
        issues.append("max_step invalid")
    if budget is not None and not (1 <= max_step <= budget):
        issues.append("max_step outside budget")
    if event == 1 and onset is not None and max_step > 0 and onset > max_step:
        issues.append("onset exceeds history")
    if event == 0 and budget is not None and max_step != budget:
        issues.append("censored run stopped before budget")
    if steps and max_step > 0 and steps[-1] != max_step:
        issues.append("history endpoint differs from max_step")
    if require_modes:
        modes = row.get("modes")
        if not isinstance(modes, dict) or not isinstance(modes.get("metadata"), dict):
            issues.append("required output-mode capture missing")
        elif not isinstance(modes.get("snapshots"), list) or not modes["snapshots"]:
            issues.append("output-mode capture has no snapshots")
    return issues


def inspect_e2(path: Path, explicit_manifest: str | None = None) -> dict[str, Any]:
    data, err = safe_json(path)
    progress = {"path": str(path), "state": "missing" if err == "missing" else "unreadable" if err else "incomplete",
                "error": err, "status": None, "record_count": 0, "completed_runs": None,
                "planned_runs": None, "expected_key_grid": None, "missing_run_count": None,
                "mode_capture_count": None, "manifest": None}
    if data is None:
        return {"data": None, "manifest_data": None, "manifest_info": None,
                "complete": False, "blockers": [err or "E2 unavailable"], "progress": progress}
    rows = data.get("records") if isinstance(data.get("records"), list) else []
    progress.update(status=data.get("status"), record_count=len(rows),
                    completed_runs=data.get("completed_runs"), planned_runs=data.get("planned_runs"))
    manifest, mi = read_manifest(data, explicit_manifest, DEFAULT_E2_MANIFEST)
    progress["manifest"] = mi
    blockers: list[str] = []
    if manifest is None or mi["state"] != "ok":
        blockers.append("E2 frozen manifest missing or SHA-256 mismatch")
        return {"data": data, "manifest_data": manifest, "manifest_info": mi,
                "manifest_path": mi.get("path"), "complete": False, "blockers": blockers, "progress": progress}
    pairs = manifest.get("minimum_count_matched_pairs", [])
    seeds = manifest.get("training_plan", {}).get("init_seeds", [])
    try:
        pair_ids = [int(p["pair"]) for p in pairs]
        seed_ids = [int(s) for s in seeds]
    except (KeyError, TypeError, ValueError):
        pair_ids, seed_ids = [], []
    if len(pair_ids) != 8 or len(set(pair_ids)) != 8 or len(seed_ids) != 8 or len(set(seed_ids)) != 8:
        blockers.append("E2 manifest is not 8 pairs × 8 unique seeds")
    expected = {(p, a, s) for p in pair_ids for a in ("low", "high") for s in seed_ids}
    grid = check_grid(rows, expected, lambda r: (int(r["pair"]), str(r["arm"]), int(r["seed"])))
    progress["expected_key_grid"] = {k: v for k, v in grid.items() if k != "missing_keys"}
    progress["missing_run_count"] = grid["missing_count"]
    if not grid["complete"]:
        blockers.append("E2 expected run grid incomplete or has duplicate/unexpected keys")
    if optional_int(data.get("planned_runs"), -1) != len(expected):
        blockers.append("E2 planned_runs differs from manifest grid")
    if data.get("completed_runs") is not None and optional_int(data.get("completed_runs"), -1) != len(expected):
        blockers.append("E2 completed_runs differs from manifest grid")
    if manifest.get("training_plan", {}).get("weight_decay") is None:
        blockers.append("E2 manifest omits parity weight_decay")
    status = str(data.get("status", "")).lower()
    if status in {"running", "checkpointed", "in_progress", "in progress", "waiting_for_shared_gpu", "queued", "pending"}:
        blockers.append(f"E2 status is still {status}")
    captures = capture_seeds(data.get("capture_seeds"))
    progress["capture_seeds"] = sorted(captures)
    if captures != {0, 1}:
        blockers.append("E2 output-mode capture seeds are not exactly 0 and 1")
    budget = manifest.get("training_plan", {}).get("steps")
    invalid = []
    captured_keys = set()
    for row in rows:
        try:
            req_modes = int(row.get("seed", -1)) in captures
        except (TypeError, ValueError):
            req_modes = False
        issues = validate_record(row, int(budget) if budget is not None else None, req_modes)
        try:
            pair_def = next(p for p in pairs if int(p["pair"]) == int(row["pair"]))
            arm_def = pair_def[str(row["arm"])]
            if [int(x) for x in row.get("counts", [])] != [int(x) for x in arm_def["counts"]]:
                issues.append("run counts differ from frozen E2 manifest")
            if abs(float(row.get("conditioning")) - float(arm_def["conditioning"])) > 1e-10:
                issues.append("run conditioning differs from frozen E2 manifest")
        except (StopIteration, KeyError, TypeError, ValueError):
            issues.append("cannot verify run geometry against frozen E2 manifest")
        if issues:
            invalid.append({"key": row.get("key"), "issues": issues})
        try:
            key = (int(row["pair"]), str(row["arm"]), int(row["seed"]))
            if key in expected and req_modes and row.get("modes"):
                captured_keys.add(key)
        except (KeyError, TypeError, ValueError):
            pass
    progress["invalid_record_count"] = len(invalid)
    progress["mode_capture_count"] = len(captured_keys)
    if invalid:
        blockers.append("E2 contains incomplete/internal-inconsistent records")
    expected_capture = {(p, a, s) for p in pair_ids for a in ("low", "high") for s in captures}
    if captured_keys != expected_capture:
        blockers.append("E2 missing one or more of the 32 required mode trajectories")
    complete = not blockers
    progress["state"] = "complete" if complete else "incomplete"
    return {"data": data, "manifest_data": manifest, "manifest_info": mi,
            "manifest_path": mi["path"], "complete": complete, "blockers": blockers,
            "progress": progress, "grid": grid}


def inspect_e3(path: Path, explicit_manifest: str | None = None) -> dict[str, Any]:
    data, err = safe_json(path)
    progress = {"path": str(path), "state": "missing" if err == "missing" else "unreadable" if err else "incomplete",
                "error": err, "status": None, "record_count": 0, "completed_runs": None,
                "planned_runs": None, "expected_key_grid": None, "missing_run_count": None,
                "manifest": None}
    if data is None:
        return {"data": None, "manifest_data": None, "manifest_info": None,
                "complete": False, "blockers": [err or "E3 unavailable"], "progress": progress}
    rows = data.get("records") if isinstance(data.get("records"), list) else []
    progress.update(status=data.get("status"), record_count=len(rows),
                    completed_runs=data.get("completed_runs"), planned_runs=data.get("planned_runs"))
    manifest, mi = read_manifest(data, explicit_manifest)
    progress["manifest"] = mi
    blockers: list[str] = []
    if manifest is None or mi["state"] != "ok":
        blockers.append("E3 v2 manifest missing or SHA-256 mismatch")
        return {"data": data, "manifest_data": manifest, "manifest_info": mi,
                "manifest_path": mi.get("path"), "complete": False, "blockers": blockers, "progress": progress}
    designs = manifest.get("task_designs", [])
    seeds = manifest.get("init_seeds", [])
    try:
        dkeys = [(str(d["task"]), int(d["cid"]), str(d["role"])) for d in designs]
        seed_ids = [int(s) for s in seeds]
    except (KeyError, TypeError, ValueError):
        dkeys, seed_ids = [], []
    if len(dkeys) != len(set(dkeys)):
        blockers.append("E3 manifest has duplicate task/cid/role keys")
    expected = {(t, cid, role, seed) for t, cid, role in dkeys for seed in seed_ids}
    grid = check_grid(rows, expected, lambda r: (
        str(r["task"]), int(r["cid"]), str(r["role"]), int(r["seed"])))
    progress["expected_key_grid"] = {k: v for k, v in grid.items() if k != "missing_keys"}
    progress["missing_run_count"] = grid["missing_count"]
    if not grid["complete"]:
        blockers.append("E3 expected run grid incomplete or has duplicate/unexpected keys")
    if data.get("planned_runs") is not None and optional_int(data.get("planned_runs"), -1) != len(expected):
        blockers.append("E3 planned_runs differs from manifest grid")
    if data.get("completed_runs") is not None and optional_int(data.get("completed_runs"), -1) != len(expected):
        blockers.append("E3 completed_runs differs from manifest grid")
    if len(designs) != 32 or len(seed_ids) != 8 or len(expected) != 256:
        blockers.append("E3 manifest is not 32 groups × 8 seeds")
    role_counts = Counter(str(d.get("role")) for d in designs)
    if role_counts.get("primary", 0) != 24 or role_counts.get("below_coverage_control", 0) != 8:
        blockers.append("E3 manifest is not 12 primary + 4 controls per topology")
    task_counts = Counter(str(d.get("task")) for d in designs)
    if len(task_counts) != 2 or any(v != 16 for v in task_counts.values()):
        blockers.append("E3 manifest does not specify 16 groups per topology")
    for task in task_counts:
        task_roles = Counter(str(d.get("role")) for d in designs if str(d.get("task")) == task)
        if task_roles.get("primary", 0) != 12 or task_roles.get("below_coverage_control", 0) != 4:
            blockers.append(f"E3 manifest has unexpected primary/control split for {task}")
    status = str(data.get("status", "")).lower()
    if status in {"running", "checkpointed", "in_progress", "in progress", "waiting_for_shared_gpu", "queued", "pending"}:
        blockers.append(f"E3 status is still {status}")
    design_by = {(str(d["task"]), int(d["cid"]), str(d["role"])): d for d in designs}
    invalid = []
    for row in rows:
        key = safe_key(lambda r: (str(r["task"]), int(r["cid"]), str(r["role"])), row)
        if key not in design_by:
            continue
        d = design_by[key]
        budget = d.get("steps", d.get("budget", manifest.get("training", {}).get("steps")))
        issues = validate_record(row, int(budget) if budget is not None else None)
        for field in ("conditioning", "coverage"):
            if field in d and field in row:
                try:
                    if abs(float(row[field]) - float(d[field])) > 1e-10:
                        issues.append(f"{field} differs from frozen manifest")
                except (TypeError, ValueError):
                    issues.append(f"{field} invalid for frozen-manifest comparison")
        for field in ("conditioning_threshold", "predicted_any_seed_event"):
            if field in d and field in row and d[field] != row[field]:
                if isinstance(d[field], (int, float)) and isinstance(row[field], (int, float)):
                    if abs(float(d[field]) - float(row[field])) > 1e-12:
                        issues.append(f"{field} differs from manifest")
                else:
                    issues.append(f"{field} differs from manifest")
        if issues:
            invalid.append({"key": row.get("key", key), "issues": issues})
    progress["invalid_record_count"] = len(invalid)
    if invalid:
        blockers.append("E3 contains incomplete/internal-inconsistent records")
    complete = not blockers
    progress["state"] = "complete" if complete else "incomplete"
    return {"data": data, "manifest_data": manifest, "manifest_info": mi,
            "manifest_path": mi["path"], "complete": complete, "blockers": blockers,
            "progress": progress, "grid": grid}


def km_rmst(rows: list[dict[str, Any]], tau: float) -> float:
    obs = []
    for row in rows:
        event, onset = event_onset(row)
        budget = float(row.get("budget", tau))
        max_step = float(row.get("max_step", budget))
        obs.append((min(onset, tau), 1) if event == 1 and onset is not None
                   else (min(max_step, tau), 0))
    survival, prev, area = 1.0, 0.0, 0.0
    for t in sorted({x[0] for x in obs}):
        area += survival * max(0.0, t - prev)
        if t >= tau:
            prev = tau
            break
        at_risk = sum(tt >= t for tt, _ in obs)
        events = sum(e for tt, e in obs if tt == t)
        if at_risk and events:
            survival *= 1.0 - events / at_risk
        prev = t
    if prev < tau:
        area += survival * (tau - prev)
    return float(min(max(area, 0.0), tau))


def wilson_interval(k: int, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p, z2 = k / n, z * z
    den = 1 + z2 / n
    center = (p + z2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def rank_corr(x, y) -> float | None:
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[ok], ya[ok]
    if len(xa) < 3 or np.ptp(xa) == 0 or np.ptp(ya) == 0:
        return None
    rx, ry = rankdata(xa).astype(float), rankdata(ya).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float(rx @ rx) * float(ry @ ry))
    return float((rx @ ry) / den) if den else None


def exact_sign_flip(diffs: list[float]) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d):
        return {"n_pairs": 0, "mean_difference": None, "p_two_sided": None, "permutations": 0}
    observed = float(np.mean(d))
    null = [float(np.mean(d * np.asarray(signs)))
            for signs in itertools.product((-1.0, 1.0), repeat=len(d))]
    p = sum(abs(x) >= abs(observed) - 1e-12 for x in null) / len(null)
    return {"n_pairs": len(d), "mean_difference": observed, "p_two_sided": float(p),
            "permutations": len(null),
            "assumption": "arm labels exchangeable within pair / sign symmetry under null; deterministic assignment does not guarantee this"}


def walsh_rows() -> tuple[np.ndarray, list[int]]:
    masks = sorted(range(1, 8), key=lambda m: (m.bit_count(), m))
    x = np.array([[(-1.0 if (pattern & mask).bit_count() % 2 else 1.0)
                   for mask in masks] for pattern in range(8)])
    return x, masks


def target_geometry(counts: list[int], weight_decay: float) -> dict[str, Any]:
    x, masks = walsh_rows()
    p = np.asarray(counts, dtype=float)
    p /= p.sum()
    g = (x.T * p) @ x / 7.0
    eig, vec = np.linalg.eigh((g + g.T) / 2)
    ti = masks.index(7)
    weights = vec[ti, :] ** 2
    min_idx = np.flatnonzero(np.isclose(eig, eig[0], rtol=MODE_RTOL, atol=MODE_ATOL))
    groups: list[list[int]] = []
    for j in np.argsort(eig):
        if not groups or not np.isclose(eig[j], eig[groups[-1][-1]], rtol=MODE_RTOL, atol=MODE_ATOL):
            groups.append([int(j)])
        else:
            groups[-1].append(int(j))
    target_modal_time = sum(
        float(np.sum(weights[ids])) / (float(np.mean(eig[ids])) + weight_decay)
        for ids in groups
    )
    sorted_counts = sorted(int(c) for c in counts)
    return {
        "lambda_min": float(eig[0]),
        "target_modal_time": float(target_modal_time),
        "target_min_mass": float(np.sum(weights[min_idx])),
        "minimum_count": sorted_counts[0],
        "second_count": sorted_counts[1],
        "two_tail_mass": float(sum(sorted_counts[:2]) / sum(sorted_counts)),
        "eigenvalues": eig.tolist(), "target_weights": weights.tolist(),
        "trace": float(np.trace(g)),
    }


def crossed_bootstrap(arm_map, pair_ids, seeds, tau_map,
                     reps: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED):
    rng = np.random.default_rng(seed)
    event_draws, rmst_draws = np.empty(reps), np.empty(reps)
    for b in range(reps):
        ps = rng.choice(pair_ids, size=len(pair_ids), replace=True)
        # Reuse this one initialization-seed sample across every resampled pair.
        ss = rng.choice(seeds, size=len(seeds), replace=True)
        de, dr = [], []
        for pair in ps:
            low = [arm_map[(int(pair), "low", int(s))] for s in ss]
            high = [arm_map[(int(pair), "high", int(s))] for s in ss]
            de.append(np.mean([int(r["event"]) for r in high]) - np.mean([int(r["event"]) for r in low]))
            tau = float(tau_map[int(pair)])
            dr.append(km_rmst(high, tau) - km_rmst(low, tau))
        event_draws[b], rmst_draws[b] = np.mean(de), np.mean(dr)
    def ci(x):
        return [float(v) for v in np.quantile(x, [0.025, 0.975])]
    return {
        "event_rate_difference_high_minus_low_ci95": ci(event_draws),
        "rmst_difference_high_minus_low_ci95": ci(rmst_draws),
        "replicates": reps,
        "resampling": "crossed pair × init-seed bootstrap; one common resampled seed vector is reused across sampled pairs",
    }


def analyze_e2(e2: dict[str, Any]) -> dict[str, Any]:
    manifest, data = e2["manifest_data"], e2["data"]
    plan = manifest["training_plan"]
    wd = float(plan["weight_decay"])
    pairs = sorted(int(p["pair"]) for p in manifest["minimum_count_matched_pairs"])
    seeds = sorted(int(s) for s in plan["init_seeds"])
    definitions = {int(p["pair"]): p for p in manifest["minimum_count_matched_pairs"]}
    arm_map = {(int(r["pair"]), str(r["arm"]), int(r["seed"])): r for r in data["records"]}
    tau_map, rows = {}, []
    for pair in pairs:
        d = definitions[pair]
        arm_static, arm_out = {}, {}
        for arm in ("low", "high"):
            meta = d[arm]
            counts = [int(x) for x in meta["counts"]]
            stat = target_geometry(counts, wd)
            stat["conditioning_reconstruction_error"] = float(meta["conditioning"]) - stat["lambda_min"] - 1e-8
            arm_static[arm] = stat
            rr = [arm_map[(pair, arm, s)] for s in seeds]
            budgets = {int(r["budget"]) for r in rr}
            if len(budgets) != 1:
                raise ValueError(f"E2 pair {pair}/{arm} mixes budgets")
            arm_out[arm] = {
                "records": rr, "budget": float(next(iter(budgets))),
                "n_events": sum(int(r["event"]) for r in rr),
            }
        if arm_out["low"]["budget"] != arm_out["high"]["budget"]:
            raise ValueError(f"E2 pair {pair} low/high budgets differ")
        tau = arm_out["low"]["budget"]
        tau_map[pair] = tau
        for arm in ("low", "high"):
            arm_out[arm]["event_rate"] = arm_out[arm]["n_events"] / len(seeds)
            arm_out[arm]["rmst"] = km_rmst(arm_out[arm]["records"], tau)
        lo, hi = arm_static["low"], arm_static["high"]
        ol, oh = arm_out["low"], arm_out["high"]
        rows.append({
            "pair": pair, "seeds_per_arm": len(seeds), "budget": tau,
            "event_rate_low": ol["event_rate"], "event_rate_high": oh["event_rate"],
            "event_rate_difference_high_minus_low": oh["event_rate"] - ol["event_rate"],
            "rmst_low": ol["rmst"], "rmst_high": oh["rmst"],
            "rmst_difference_high_minus_low": oh["rmst"] - ol["rmst"],
            "any_seed_event_low": bool(ol["n_events"]), "any_seed_event_high": bool(oh["n_events"]),
            "lambda_min_low": lo["lambda_min"], "lambda_min_high": hi["lambda_min"],
            "lambda_min_difference_high_minus_low": hi["lambda_min"] - lo["lambda_min"],
            "target_modal_time_low": lo["target_modal_time"], "target_modal_time_high": hi["target_modal_time"],
            "target_modal_time_difference_high_minus_low": hi["target_modal_time"] - lo["target_modal_time"],
            "target_min_mass_low": lo["target_min_mass"], "target_min_mass_high": hi["target_min_mass"],
            "minimum_count_low": lo["minimum_count"], "minimum_count_high": hi["minimum_count"],
            "minimum_count_difference_high_minus_low": hi["minimum_count"] - lo["minimum_count"],
            "second_count_low": lo["second_count"], "second_count_high": hi["second_count"],
            "second_count_difference_high_minus_low": hi["second_count"] - lo["second_count"],
            "two_tail_mass_low": lo["two_tail_mass"], "two_tail_mass_high": hi["two_tail_mass"],
            "two_tail_mass_difference_high_minus_low": hi["two_tail_mass"] - lo["two_tail_mass"],
            "coverage_low": float(d["low"]["coverage"]), "coverage_high": float(d["high"]["coverage"]),
            "manifest_conditioning_ratio": float(d["conditioning_ratio"]),
            "max_abs_conditioning_reconstruction_error": max(
                abs(lo["conditioning_reconstruction_error"]), abs(hi["conditioning_reconstruction_error"])),
        })
    feature_columns = {
        "raw_lambda_min": "lambda_min_difference_high_minus_low",
        "target_modal_time": "target_modal_time_difference_high_minus_low",
        "minimum_count": "minimum_count_difference_high_minus_low",
        "second_count": "second_count_difference_high_minus_low",
        "two_tail_mass": "two_tail_mass_difference_high_minus_low",
    }
    y_event = [r["event_rate_difference_high_minus_low"] for r in rows]
    y_rmst = [r["rmst_difference_high_minus_low"] for r in rows]
    comparisons = {}
    for name, col in feature_columns.items():
        x = [float(r[col]) for r in rows]
        comparisons[name] = {
            "n_pairs": len(rows), "delta_range": [min(x), max(x)],
            "event_rate_difference_spearman": rank_corr(x, y_event),
            "rmst_difference_spearman": rank_corr(x, y_rmst),
            "all_deltas_tied": len(set(x)) == 1,
        }
    de = [r["event_rate_difference_high_minus_low"] for r in rows]
    dr = [r["rmst_difference_high_minus_low"] for r in rows]
    return {
        "n_pairs": len(rows), "n_runs": len(data["records"]), "seeds": seeds,
        "weight_decay_from_manifest": wd, "budgets": sorted({int(r["budget"]) for r in data["records"]}),
        "mean_pair_event_rate_difference_high_minus_low": float(np.mean(de)),
        "mean_pair_rmst_difference_high_minus_low": float(np.mean(dr)),
        "event_rate_exact_sign_flip": exact_sign_flip(de),
        "rmst_exact_sign_flip": exact_sign_flip(dr),
        "crossed_bootstrap": crossed_bootstrap(arm_map, pairs, seeds, tau_map),
        "within_pair_predictor_comparisons": comparisons,
        "all_minimum_counts_exactly_matched": all(r["minimum_count_difference_high_minus_low"] == 0 for r in rows),
        "two_tail_mass_exactly_matched": all(r["two_tail_mass_difference_high_minus_low"] == 0 for r in rows),
        "max_abs_conditioning_reconstruction_error": max(r["max_abs_conditioning_reconstruction_error"] for r in rows),
        "pair_results": rows,
        "interpretation_boundary": "Pair-level correlations are descriptive. Exact sign flip assumes within-pair exchangeability/sign symmetry; design did not randomize high/low labels.",
    }


def low_indices(eig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(eig)
    vals = eig[order]
    min_idx = np.flatnonzero(np.isclose(eig, vals[0], rtol=MODE_RTOL, atol=MODE_ATOL))
    cut = float(vals[min(1, len(vals) - 1)])
    low2 = np.flatnonzero(eig <= cut + MODE_ATOL + MODE_RTOL * abs(cut))
    return min_idx, low2


def pick_snapshot(snaps: list[dict[str, Any]], step: int) -> dict[str, Any]:
    before = [s for s in snaps if int(s["step"]) <= step]
    return max(before, key=lambda s: int(s["step"])) if before else min(snaps, key=lambda s: int(s["step"]))


def dynamic_metrics(row: dict[str, Any], snap: dict[str, Any]) -> dict[str, Any]:
    meta = row["modes"]["metadata"]
    eig = np.asarray(meta["eigenvalues"], dtype=float)
    u = np.asarray(meta["eigenvectors_columns"], dtype=float)
    coeff = np.asarray(snap["coefficients"], dtype=float)
    modal = np.asarray(snap["modal_coefficients"], dtype=float)
    target_col = int(meta["target_basis_column"])
    if eig.shape != (7,) or u.shape != (7, 7) or coeff.shape != (7,) or modal.shape != (7,):
        raise ValueError(f"invalid 7-mode arrays for {row.get('key')}")
    if np.max(np.abs(u.T @ u - np.eye(7))) > 1e-6:
        raise ValueError(f"nonorthogonal stored eigenvectors for {row.get('key')}")
    transform_error = float(np.max(np.abs(modal - u.T @ coeff)))
    min_idx, low2 = low_indices(eig)
    energy = max(float(modal @ modal), 1e-30)
    contributions = []
    groups: list[list[int]] = []
    for j in np.argsort(eig):
        if not groups or not np.isclose(eig[j], eig[groups[-1][-1]], rtol=MODE_RTOL, atol=MODE_ATOL):
            groups.append([int(j)])
        else:
            groups[-1].append(int(j))
    for ids in groups:
        contributions.append({
            "eigenvalue_mean": float(np.mean(eig[ids])), "multiplicity": len(ids),
            "target_weight": float(np.sum(u[target_col, ids] ** 2)),
            "target_output_contribution": float(u[target_col, ids] @ modal[ids]),
            "output_modal_energy": float(np.sum(modal[ids] ** 2)),
        })
    target_coeff = float(coeff[target_col])
    reconstructed = float(u[target_col, :] @ modal)
    return {
        "step": int(snap["step"]),
        "target_output_coefficient": target_coeff,
        "target_output_coefficient_from_modes": reconstructed,
        "target_reconstruction_abs_error": abs(target_coeff - reconstructed),
        "modal_transform_max_abs_error": transform_error,
        "target_energy_fraction": float(snap.get("target_energy_fraction", target_coeff ** 2 / energy)),
        "weakest_energy_fraction_recorded": float(snap.get("weakest_energy_fraction", np.sum(modal[min_idx] ** 2) / energy)),
        "weakest_energy_fraction_recomputed": float(np.sum(modal[min_idx] ** 2) / energy),
        "low2_output_energy_fraction": float(np.sum(modal[low2] ** 2) / energy),
        "target_min_eigenspace_weight": float(np.sum(u[target_col, min_idx] ** 2)),
        "target_low2_eigenspace_weight": float(np.sum(u[target_col, low2] ** 2)),
        "target_output_contribution_from_min_eigenspace": float(u[target_col, min_idx] @ modal[min_idx]),
        "target_output_contribution_from_low2_eigenspaces": float(u[target_col, low2] @ modal[low2]),
        "target_contribution_by_eigenspace_json": json.dumps(contributions, separators=(",", ":")),
        "n_min_modes": int(len(min_idx)), "n_low2_modes_including_ties": int(len(low2)),
    }


def analyze_e1_dynamic(e2: dict[str, Any]) -> dict[str, Any]:
    data = e2["data"]
    weight_decay = float(e2["manifest_data"]["training_plan"]["weight_decay"])
    capture = capture_seeds(data.get("capture_seeds"))
    captured = [r for r in data["records"] if int(r["seed"]) in capture]
    if len(captured) != 8 * 2 * len(capture):
        raise ValueError("target-mode capture count is not the full 8-pair × 2-arm × capture-seed grid")
    anchors, snapshots_out = [], []
    fixed500 = []
    max_transform_error = max_target_error = 0.0
    for row in sorted(captured, key=lambda r: (int(r["pair"]), str(r["arm"]), int(r["seed"]))):
        hist = row["history"]
        hsteps = [int(x) for x in hist["eval_steps"]]
        hacc = dict(zip(hsteps, [float(x) for x in hist["test_acc"]]))
        snaps = row["modes"]["snapshots"]
        meta = row["modes"]["metadata"]
        if int(meta.get("target_basis_column", -1)) != 6:
            raise ValueError(f"target Walsh column is not column 6 in {row.get('key')}")
        static = target_geometry([int(x) for x in row["counts"]], weight_decay)
        if np.max(np.abs(np.asarray(meta["eigenvalues"], dtype=float) - np.asarray(static["eigenvalues"]))) > 1e-8:
            raise ValueError(f"captured mode spectrum differs from the frozen composition Gram in {row.get('key')}")
        mode_steps = [int(s["step"]) for s in snaps]
        if mode_steps != sorted(mode_steps) or len(mode_steps) != len(set(mode_steps)):
            raise ValueError(f"unordered output-mode snapshots in {row.get('key')}")
        if mode_steps != hsteps:
            raise ValueError(f"output-mode snapshots do not cover every evaluation step in {row.get('key')}")
        metrics_by_step = {}
        for snap in snaps:
            m = dynamic_metrics(row, snap)
            m.update({"pair": int(row["pair"]), "arm": str(row["arm"]), "seed": int(row["seed"]),
                      "event": int(row["event"]), "onset": row.get("onset"),
                      "test_acc": hacc.get(int(snap["step"]))})
            max_transform_error = max(max_transform_error, m["modal_transform_max_abs_error"])
            max_target_error = max(max_target_error, m["target_reconstruction_abs_error"])
            metrics_by_step[int(snap["step"])] = m
            snapshots_out.append(m.copy())
        onset = row.get("onset")
        endpoint = int(row.get("max_step", hsteps[-1]))
        if onset is None:
            goals = {"budget_minus_500": max(1, endpoint - 500), "budget_endpoint": endpoint}
        else:
            o = int(onset)
            goals = {"pre_onset": max(1, o - 500), "at_onset": o,
                     "post_onset": min(endpoint, o + 500)}
        vals = {}
        for name, step in goals.items():
            snap = pick_snapshot(snaps, step)
            m = metrics_by_step[int(snap["step"])]
            vals[name] = {k: m[k] for k in (
                "step", "test_acc", "target_output_coefficient", "target_energy_fraction",
                "weakest_energy_fraction_recomputed", "low2_output_energy_fraction",
                "target_output_contribution_from_min_eigenspace",
                "target_output_contribution_from_low2_eigenspaces")}
        meta = row["modes"]["metadata"]
        eig = np.asarray(meta["eigenvalues"], dtype=float)
        u = np.asarray(meta["eigenvectors_columns"], dtype=float)
        imin, ilow = low_indices(eig)
        target_col = int(meta["target_basis_column"])
        anchors.append({
            "pair": int(row["pair"]), "arm": str(row["arm"]), "seed": int(row["seed"]),
            "event": int(row["event"]), "onset": row.get("onset"),
            "budget": int(row["budget"]), "max_step": endpoint,
            "conditioning": float(row["conditioning"]),
            "target_min_eigenspace_weight": float(np.sum(u[target_col, imin] ** 2)),
            "target_low2_eigenspace_weight": float(np.sum(u[target_col, ilow] ** 2)),
            "weakest_dimension": int(meta.get("weakest_dimension", len(imin))),
            "anchors": vals,
        })
        if int(row["event"]) == 1 and int(onset) > 500:
            s500 = pick_snapshot(snaps, 500)
            m500 = metrics_by_step[int(s500["step"])]
            fixed500.append((int(row["pair"]), str(row["arm"]), int(row["seed"]), int(onset),
                             m500["target_output_coefficient"], m500["low2_output_energy_fraction"]))
    events = [r for r in anchors if r["event"] == 1]
    censored = [r for r in anchors if r["event"] == 0]
    def med(rows, anchor, key):
        vals = [float(r["anchors"][anchor][key]) for r in rows
                if anchor in r["anchors"] and r["anchors"][anchor].get(key) is not None]
        return float(np.median(vals)) if vals else None
    summary = {
        "n_mode_trajectories": len(anchors), "n_events": len(events), "n_censored": len(censored),
        "probe_per_pattern": sorted({int(r["modes"]["metadata"].get("probe_per_pattern", 0)) for r in captured}),
        "margin_sign": sorted({str(r["modes"]["metadata"].get("margin_sign", "unknown")) for r in captured}),
        "max_modal_transform_error": max_transform_error,
        "max_target_coefficient_reconstruction_error": max_target_error,
        "event_trajectories": {
            "n": len(events),
            "median_target_coefficient_pre_onset": med(events, "pre_onset", "target_output_coefficient"),
            "median_target_coefficient_at_onset": med(events, "at_onset", "target_output_coefficient"),
            "median_target_coefficient_post_onset": med(events, "post_onset", "target_output_coefficient"),
            "median_low2_energy_fraction_pre_onset": med(events, "pre_onset", "low2_output_energy_fraction"),
            "median_low2_energy_fraction_at_onset": med(events, "at_onset", "low2_output_energy_fraction"),
        },
        "censored_trajectories": {
            "n": len(censored),
            "median_target_coefficient_at_budget": med(censored, "budget_endpoint", "target_output_coefficient"),
            "median_low2_energy_fraction_at_budget": med(censored, "budget_endpoint", "low2_output_energy_fraction"),
        },
        "pre_onset_fixed_step_500_descriptive": {
            "n_event_trajectories_onset_after_500": len(fixed500),
            "target_coefficient_vs_onset_spearman": rank_corr([x[4] for x in fixed500], [x[3] for x in fixed500]),
            "low2_output_energy_vs_onset_spearman": rank_corr([x[5] for x in fixed500], [x[3] for x in fixed500]),
            "p_values_reported": False,
            "note": "descriptive only; two captured seeds are nested within eight selected composition pairs",
        },
        "anchor_rows": anchors,
    }
    return {"summary": summary, "anchor_rows": anchors, "snapshot_rows": snapshots_out}


def near_boundary_flags(designs: list[dict[str, Any]]):
    flags = {(str(d["task"]), int(d["cid"]), str(d["role"])): False for d in designs}
    explicit = False
    for d in designs:
        key = (str(d["task"]), int(d["cid"]), str(d["role"]))
        if d.get("near_boundary") is not None:
            flags[key] = bool(d["near_boundary"])
            explicit = True
        label = str(d.get("boundary_role", d.get("spectral_side", ""))).lower()
        if "near" in label or "boundary" in label:
            flags[key] = True
            explicit = True
    if explicit:
        return flags, "explicit frozen manifest boundary label"
    # Fallback is relative to each task's own manifest threshold; no numerical
    # cutoff is embedded in the code.
    by_task = defaultdict(list)
    for d in designs:
        if str(d.get("role")) == "primary":
            by_task[str(d["task"])].append(d)
    for rows in by_task.values():
        ratio_rows = []
        for d in rows:
            t, c = d.get("conditioning_threshold"), d.get("conditioning")
            if t is not None and c is not None and float(t) != 0:
                ratio_rows.append((float(c) / float(t), d))
        below = [x for x in ratio_rows if x[0] < 1]
        above = [x for x in ratio_rows if x[0] > 1]
        exact = [x for x in ratio_rows if x[0] == 1]
        chosen = ([max(below, key=lambda x: x[0])[1]] if below else [])
        chosen += ([min(above, key=lambda x: x[0])[1]] if above else [])
        chosen += [d for _, d in exact]
        for d in chosen:
            flags[(str(d["task"]), int(d["cid"]), str(d["role"]))] = True
    return flags, "closest primary point on each side of each topology's own manifest threshold"


def confusion(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r.get("predicted_any_seed_event") is not None]
    unscored = len(rows) - len(scored)
    if not scored:
        return {"n_compositions": 0, "n_unscored": unscored, "not_applicable": True,
                "tp": None, "fp": None, "tn": None, "fn": None, "accuracy": None}
    tp = sum(bool(r["predicted_any_seed_event"]) and r["any_seed_event"] for r in scored)
    fp = sum(bool(r["predicted_any_seed_event"]) and not r["any_seed_event"] for r in scored)
    tn = sum(not bool(r["predicted_any_seed_event"]) and not r["any_seed_event"] for r in scored)
    fn = sum(not bool(r["predicted_any_seed_event"]) and r["any_seed_event"] for r in scored)
    n = tp + fp + tn + fn
    return {"n_compositions": n, "n_unscored": unscored, "not_applicable": False,
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "accuracy": (tp + tn) / n if n else None}


def gate_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_compositions": 0, "n_runs": 0,
                "spearman_conditioning_event_rate": None, "spearman_conditioning_rmst": None}
    return {
        "n_compositions": len(rows), "n_runs": sum(r["n_seeds"] for r in rows),
        "n_events": sum(r["n_events"] for r in rows),
        "mean_composition_event_rate": float(np.mean([r["event_rate"] for r in rows])),
        "median_composition_rmst": float(np.median([r["rmst_steps"] for r in rows])),
        "spearman_conditioning_event_rate": rank_corr([r["conditioning"] for r in rows], [r["event_rate"] for r in rows]),
        "spearman_conditioning_rmst": rank_corr([r["conditioning"] for r in rows], [r["rmst_steps"] for r in rows]),
    }


def analyze_e3(e3: dict[str, Any]) -> dict[str, Any]:
    manifest, records = e3["manifest_data"], e3["data"]["records"]
    designs = manifest["task_designs"]
    seeds = sorted(int(x) for x in manifest["init_seeds"])
    flags, near_basis = near_boundary_flags(designs)
    rec_map = defaultdict(list)
    for r in records:
        rec_map[(str(r["task"]), int(r["cid"]), str(r["role"]))].append(r)
    composition_rows, design_map = [], {}
    for d in designs:
        key = (str(d["task"]), int(d["cid"]), str(d["role"]))
        design_map[key] = d
        rs = sorted(rec_map[key], key=lambda r: int(r["seed"]))
        k, n = sum(int(r["event"]) for r in rs), len(rs)
        low, high = wilson_interval(k, n)
        budgets = {int(r["budget"]) for r in rs}
        if len(budgets) != 1:
            raise ValueError(f"E3 {key} has mixed budgets")
        budget = float(next(iter(budgets)))
        wd = d.get("weight_decay", manifest.get("training", {}).get("weight_decay"))
        threshold = d.get("conditioning_threshold")
        predicted_raw = d.get("predicted_any_seed_event")
        pred = None if predicted_raw is None else bool(predicted_raw)
        composition_rows.append({
            "task": key[0], "cid": key[1], "role": key[2], "n_seeds": n, "n_events": k,
            "event_rate": k / n if n else None, "wilson95_low": low, "wilson95_high": high,
            "any_seed_event": bool(k), "predicted_any_seed_event": pred,
            "prediction_correct": (bool(k) == pred) if pred is not None else None,
            "conditioning": float(d["conditioning"]), "coverage": float(d["coverage"]),
            "conditioning_threshold": float(threshold) if threshold is not None else None,
            "conditioning_ratio_to_manifest_threshold": float(d["conditioning"]) / float(threshold) if threshold not in (None, 0) else None,
            "near_boundary": flags[key], "near_boundary_basis": near_basis,
            "weight_decay": float(wd) if wd is not None else None, "budget": budget,
            "rmst_steps": km_rmst(rs, budget), "seed_ids": ";".join(str(int(r["seed"])) for r in rs),
        })
    config_groups = defaultdict(list)
    for r in composition_rows:
        config_groups[(r["task"], r["weight_decay"], r["budget"])].append(r)
    summaries = []
    for (task, wd, budget), rows in sorted(config_groups.items(), key=lambda x: repr(x[0])):
        primary = [r for r in rows if r["role"] == "primary"]
        controls = [r for r in rows if r["role"] == "below_coverage_control"]
        near = [r for r in primary if r["near_boundary"]]
        summaries.append({
            "task": task, "weight_decay": wd, "budget": budget,
            "primary_highcoverage": {
                **gate_summary(primary), "confusion": confusion(primary),
                "near_boundary_n": len(near), "near_boundary_confusion": confusion(near),
                "near_boundary_rows": [
                    {"cid": r["cid"], "predicted_any_seed_event": r["predicted_any_seed_event"],
                     "any_seed_event": r["any_seed_event"], "event_rate": r["event_rate"],
                     "wilson95": [r["wilson95_low"], r["wilson95_high"]]}
                    for r in near
                ],
            },
            "below_coverage_controls": {
                **gate_summary(controls), "confusion": confusion(controls),
                "event_rate_wilson_by_cid": [
                    {"cid": r["cid"], "event_rate": r["event_rate"],
                     "wilson95": [r["wilson95_low"], r["wilson95_high"]],
                     "any_seed_event": r["any_seed_event"]} for r in controls
                ],
            },
            "all_groups_separate_descriptive": gate_summary(rows),
        })
    return {
        "manifest_path": e3["manifest_path"], "manifest_sha256": e3["manifest_info"]["actual_sha256"],
        "manifest_stage": manifest.get("stage"), "n_groups": len(designs),
        "n_runs": len(records), "seeds": seeds, "near_boundary_basis": near_basis,
        "task_configs_not_pooled": summaries,
        "composition_results": sorted(composition_rows, key=lambda r: (r["task"], r["role"], r["cid"])),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def progress_report(e2, e3, blockers):
    a, b = e2["progress"], e3["progress"]
    lines = [
        "# Follow-up analysis progress", "",
        "Final E2/E1-dynamic/E3 statistics were not generated: one or more manifest-linked run grids are incomplete or unvalidated. No partial outcome summaries or composition CSVs were produced.",
        "", "## E2", "",
        f"- Input: {a['path']}; state={a['state']}; status={a.get('status')}.",
        f"- Records={a.get('record_count')}; completed={a.get('completed_runs')}; planned={a.get('planned_runs')}; mode captures={a.get('mode_capture_count')}.",
        f"- Manifest={((a.get('manifest') or {}).get('path'))}; SHA state={((a.get('manifest') or {}).get('state'))}.",
        "", "## E3", "",
        f"- Input: {b['path']}; state={b['state']}; status={b.get('status')}.",
        f"- Records={b.get('record_count')}; completed={b.get('completed_runs')}; planned={b.get('planned_runs')}.",
        f"- Manifest={((b.get('manifest') or {}).get('path'))}; SHA state={((b.get('manifest') or {}).get('state'))}.",
        "", "## Blockers", "",
    ]
    lines.extend(f"- {x}" for x in blockers)
    lines += ["", "After both run grids complete, rerun with conda environment all-in-rag. If gates_training.json does not carry its manifest pointer, pass the provided path using --e3-manifest. Thresholds are read from that manifest.", ""]
    return "\n".join(lines)


def component_progress_report(component: str, component_data: dict[str, Any], blockers: list[str]) -> str:
    p = component_data["progress"]
    lines = [
        f"# Follow-up analysis progress: {component.upper()}", "",
        f"No {component.upper()} endpoint statistics were produced because its own manifest-linked run grid is incomplete or invalid. No partial composition rows were removed or analyzed.",
        "", f"- Input: {p['path']}; state={p['state']}; status={p.get('status')}.",
        f"- Records={p.get('record_count')}; completed={p.get('completed_runs')}; planned={p.get('planned_runs')}.",
        f"- Manifest={((p.get('manifest') or {}).get('path'))}; SHA state={((p.get('manifest') or {}).get('state'))}.",
    ]
    if component == "e2":
        lines.append(f"- Captured output-mode trajectories={p.get('mode_capture_count')} (planned 32).")
    lines += ["", "Blockers:", ""]
    lines.extend(f"- {x}" for x in blockers)
    lines.append("")
    return "\n".join(lines)


def final_report(result):
    e2, dyn, e3 = result["e2"], result["e1_dynamic"]["summary"], result["e3"]
    lines = [
        "# E2 / E1 dynamic / E3 follow-up results", "",
        "All manifest-linked run grids passed integrity checks. E2 uses eight selected pairs as the composition unit; crossed bootstrap resamples pairs and initialization seeds with the same sampled seed vector reused across pairs. Exact sign-flip results assume within-pair arm exchangeability/sign symmetry and are not a randomized-test guarantee.",
        "", "## E2: fixed parity pairs", "",
        f"{e2['n_pairs']} pairs, {e2['n_runs']} runs; weight decay from manifest={e2['weight_decay_from_manifest']}; budgets={e2['budgets']}. Mean high-minus-low event-rate difference={e2['mean_pair_event_rate_difference_high_minus_low']:.3f}; exact two-sided sign-flip p={e2['event_rate_exact_sign_flip']['p_two_sided']:.4f}; crossed-bootstrap 95% CI={e2['crossed_bootstrap']['event_rate_difference_high_minus_low_ci95']}. Mean RMST difference={e2['mean_pair_rmst_difference_high_minus_low']:.1f}; p={e2['rmst_exact_sign_flip']['p_two_sided']:.4f}; CI={e2['crossed_bootstrap']['rmst_difference_high_minus_low_ci95']}.",
        "", "Within-pair predictor-difference associations (n=8, descriptive):", "",
        "| Predictor | event-rate difference rho | RMST difference rho | difference range |",
        "|---|---:|---:|---:|",
    ]
    for name, r in e2["within_pair_predictor_comparisons"].items():
        lines.append(f"| {name} | {r['event_rate_difference_spearman']} | {r['rmst_difference_spearman']} | {r['delta_range']} |")
    lines += [
        "", f"Minimum count matched in all pairs: {e2['all_minimum_counts_exactly_matched']}; two-tail mass matched in all pairs: {e2['two_tail_mass_exactly_matched']}. All pair rows, including ties and raw-lambda reversals, are in the E2 CSV.",
        "Decision rule fixed to the existing endpoints: raw lambda predicts event-rate differences in its own direction and RMST in the opposite direction; target modal time predicts the reverse; minimum count is tied by design. Compare only their pair-level rank associations with the pre-specified event-rate and RMST differences, retain every tied/reverse pair, and treat sign-flip as an overall pair-effect test rather than a predictor-superiority test. Since second count/two-tail mass varies, this design alone cannot establish unique spectral causality.",
        "", "## E1 dynamic output modes: seeds 0/1", "",
        f"{dyn['n_mode_trajectories']} trajectories ({dyn['n_events']} events, {dyn['n_censored']} censored), with {dyn['probe_per_pattern']} random background probes per support pattern. Saved modal outputs reconstruct the target coefficient with maximum absolute error {dyn['max_target_coefficient_reconstruction_error']:.2g}. Event-run median target coefficient pre/on/post onset: {dyn['event_trajectories']['median_target_coefficient_pre_onset']}, {dyn['event_trajectories']['median_target_coefficient_at_onset']}, {dyn['event_trajectories']['median_target_coefficient_post_onset']}; low-two-mode output energy fraction pre/onset: {dyn['event_trajectories']['median_low2_energy_fraction_pre_onset']}, {dyn['event_trajectories']['median_low2_energy_fraction_at_onset']}. These are descriptive conditional-margin trajectories, not a causal test; every snapshot is retained in CSV.",
        "", "## E3 gate validation, configs separated by topology", "",
    ]
    for g in e3["task_configs_not_pooled"]:
        p, c = g["primary_highcoverage"], g["below_coverage_controls"]
        lines.append(
            f"- {g['task']} (weight decay={g['weight_decay']}, budget={g['budget']}): primary n={p['n_compositions']} compositions/{p['n_runs']} seeds, conditioning-event-rate rho={p['spearman_conditioning_event_rate']}, conditioning-RMST rho={p['spearman_conditioning_rmst']}; confusion TP/FP/TN/FN={p['confusion']['tp']}/{p['confusion']['fp']}/{p['confusion']['tn']}/{p['confusion']['fn']}. Near-boundary n={p['near_boundary_n']}, confusion={p['near_boundary_confusion']}, rows={p['near_boundary_rows']}. Below-coverage controls n={c['n_compositions']}; primary and control Wilson intervals are in E3 CSV."
        )
    lines += [
        "", f"E3 manifest: {e3['manifest_path']} (SHA-256 {e3['manifest_sha256']}). Thresholds and frozen any-seed predictions were read from and cross-checked against the manifest; none were hardcoded. Near-boundary rows use explicit manifest labels or, if absent, the closest primary point on either side of that topology's threshold.",
        "", "Complete pair, trajectory, snapshot, and composition rows are in followup_analysis*.csv; JSON retains summaries and provenance.", "",
    ]
    return "\n".join(lines)


def final_report_e2(e2: dict[str, Any], dynamic: dict[str, Any]) -> str:
    d = dynamic["summary"]
    lines = [
        "# E2 / E1 dynamic follow-up results", "",
        "Only the complete E2 component is analyzed here. E3 was not required or read. E2 uses the eight selected pairs as the composition unit; crossed bootstrap resamples pair and init seed with a common sampled seed vector across pairs. The exact sign-flip test assumes within-pair arm exchangeability/sign symmetry; it is not a randomized-test guarantee.",
        "", "## E2 pair outcomes", "",
        f"{e2['n_pairs']} pairs / {e2['n_runs']} runs; manifest weight decay={e2['weight_decay_from_manifest']}, budgets={e2['budgets']}. High-minus-low event-rate difference={e2['mean_pair_event_rate_difference_high_minus_low']:.3f}, exact sign-flip p={e2['event_rate_exact_sign_flip']['p_two_sided']:.4f}, crossed-bootstrap 95% CI={e2['crossed_bootstrap']['event_rate_difference_high_minus_low_ci95']}. High-minus-low RMST difference={e2['mean_pair_rmst_difference_high_minus_low']:.1f}, p={e2['rmst_exact_sign_flip']['p_two_sided']:.4f}, CI={e2['crossed_bootstrap']['rmst_difference_high_minus_low_ci95']}.",
        "", "Within-pair feature-difference associations (n=8, descriptive):", "",
        "| Predictor | event-rate difference rho | RMST difference rho | delta range |",
        "|---|---:|---:|---:|",
    ]
    for name, r in e2["within_pair_predictor_comparisons"].items():
        lines.append(f"| {name} | {r['event_rate_difference_spearman']} | {r['rmst_difference_spearman']} | {r['delta_range']} |")
    lines += [
        "", f"Minimum count matched in all pairs={e2['all_minimum_counts_exactly_matched']}; two-tail mass matched in all pairs={e2['two_tail_mass_exactly_matched']}. All pairs, including ties and raw-lambda reversals, are retained in the paired CSV.",
        "Decision rule: keep the existing event-rate and RMST endpoints. Raw lambda predicts event-rate differences in its own direction and RMST in the opposite direction; target modal time predicts the reverse; minimum count is tied by design. Compare only pair-level rank associations with the two pre-specified differences. Sign-flip tests the average pair effect, not predictor superiority. Since second count/two-tail mass varies, E2 alone cannot establish unique spectral causality.",
        "", "## E1 dynamic output modes (captured seeds 0/1)", "",
        f"{d['n_mode_trajectories']} trajectories ({d['n_events']} events, {d['n_censored']} censored), with {d['probe_per_pattern']} random background probes per support pattern. Stored eigencoordinates reconstruct the target coefficient within {d['max_target_coefficient_reconstruction_error']:.2g}. Median target coefficient pre/on/post onset={d['event_trajectories']['median_target_coefficient_pre_onset']}, {d['event_trajectories']['median_target_coefficient_at_onset']}, {d['event_trajectories']['median_target_coefficient_post_onset']}; low-two-mode output-energy fraction pre/onset={d['event_trajectories']['median_low2_energy_fraction_pre_onset']}, {d['event_trajectories']['median_low2_energy_fraction_at_onset']}. These are descriptive conditional-margin trajectories, not a causal test; all captured snapshots are retained in CSV.",
        "",
    ]
    return "\n".join(lines)


def final_report_e3(e3: dict[str, Any]) -> str:
    lines = [
        "# E3 gate follow-up results", "",
        "Only the complete E3 component is analyzed here. E2 was not required or read. Frozen thresholds/predictions are taken from the v2 manifest and SHA-checked; the two topologies and any distinct budgets/weight decays are summarized separately.",
        "", f"Manifest: {e3['manifest_path']} (SHA-256 {e3['manifest_sha256']}); {e3['n_groups']} compositions / {e3['n_runs']} seed runs.",
        f"Near-boundary designation: {e3['near_boundary_basis']}.", "",
    ]
    for g in e3["task_configs_not_pooled"]:
        p, c = g["primary_highcoverage"], g["below_coverage_controls"]
        lines.append(
            f"- {g['task']} (weight decay={g['weight_decay']}, budget={g['budget']}): primary n={p['n_compositions']} compositions/{p['n_runs']} seeds; conditioning-event-rate rho={p['spearman_conditioning_event_rate']}, conditioning-RMST rho={p['spearman_conditioning_rmst']}; confusion TP/FP/TN/FN={p['confusion']['tp']}/{p['confusion']['fp']}/{p['confusion']['tn']}/{p['confusion']['fn']}. Near-boundary n={p['near_boundary_n']}, confusion={p['near_boundary_confusion']}, rows={p['near_boundary_rows']}. Below-coverage controls n={c['n_compositions']}; Wilson intervals by cid are in CSV."
        )
    lines += ["", "Every primary/control composition and its 8-seed event rate with Wilson interval is retained in followup_analysis_e3_complete_compositions.csv.", ""]
    return "\n".join(lines)


def self_check():
    expected = {(0, "low", 0), (0, "high", 0), (0, "low", 1), (0, "high", 1)}
    rows = [{"pair": 0, "arm": a, "seed": s} for s in (0, 1) for a in ("low", "high")]
    full = check_grid(rows, expected, lambda r: (r["pair"], r["arm"], r["seed"]))
    partial = check_grid(rows[:-1], expected, lambda r: (r["pair"], r["arm"], r["seed"]))
    assert full["complete"] and partial["missing_count"] == 1 and not partial["complete"]
    assert km_rmst([{"event": 0, "onset": None, "budget": 100, "max_step": 100}], 100) == 100
    assert km_rmst([{"event": 1, "onset": 20, "budget": 100, "max_step": 40}], 100) == 20
    a, b = wilson_interval(0, 8), wilson_interval(8, 8)
    assert a[0] == 0 and a[1] < 1 and b[0] > 0 and b[1] == 1
    snaps = [{"step": 1}, {"step": 10}]
    assert pick_snapshot(snaps, 0)["step"] == 1 and pick_snapshot(snaps, 99)["step"] == 10
    assert exact_sign_flip([0.0] * 8)["permutations"] == 256
    assert not final_grid_ready({"complete": True}, {"complete": False})
    assert final_grid_ready({"complete": True}, {"complete": True})
    assert component_ready("e2", {"complete": True}, None)
    assert not component_ready("e2", {"complete": False}, {"complete": True})
    assert component_ready("e3", None, {"complete": True})
    assert not component_ready("all", {"complete": True}, {"complete": False})
    control_prediction = confusion([{"predicted_any_seed_event": None, "any_seed_event": True}])
    assert control_prediction["not_applicable"] and control_prediction["n_compositions"] == 0
    assert control_prediction["tp"] is None and control_prediction["n_unscored"] == 1
    # Arbitrary fixture thresholds verify dynamic manifest reading.
    design = [
        {"task": "toy", "cid": 0, "role": "primary", "conditioning": 0.39, "conditioning_threshold": 0.40},
        {"task": "toy", "cid": 1, "role": "primary", "conditioning": 0.41, "conditioning_threshold": 0.40},
        {"task": "toy", "cid": 2, "role": "primary", "conditioning": 0.10, "conditioning_threshold": 0.40},
    ]
    flags, _ = near_boundary_flags(design)
    assert flags[("toy", 0, "primary")] and flags[("toy", 1, "primary")]
    assert not flags[("toy", 2, "primary")]
    print("synthetic completeness/endpoints self-check passed; no files written")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e2", default=str(DEFAULT_E2))
    ap.add_argument("--e3", default=str(DEFAULT_E3))
    ap.add_argument("--e2-manifest")
    ap.add_argument("--e3-manifest", help="normally read from gates_training.json")
    ap.add_argument("--component", choices=("all", "e2", "e3"), default="all",
                    help="all requires E2 and E3; e2 runs paired outcomes plus E1 dynamic modes; e3 runs gate validation alone")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        self_check()
        return
    if "all-in-rag" not in sys.executable.lower():
        raise RuntimeError(f"Activate conda environment all-in-rag first; active Python: {sys.executable}")
    e2 = inspect_e2(resolve_path(args.e2), args.e2_manifest) if args.component in ("all", "e2") else None
    e3 = inspect_e3(resolve_path(args.e3), args.e3_manifest) if args.component in ("all", "e3") else None
    blockers = []
    if e2 is not None:
        blockers.extend(f"E2: {x}" for x in e2["blockers"])
    if e3 is not None:
        blockers.extend(f"E3: {x}" for x in e3["blockers"])
    if not component_ready(args.component, e2, e3):
        if args.component == "all":
            progress_path, report_path = PROGRESS_JSON, REPORT_MD
            stale_paths = (RESULT_JSON, E2_CSV, E1_CSV, E1_MODES_CSV, E3_CSV)
            progress = {
                "status": "incomplete", "component": "all", "final_results_written": False,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.executable, "thread_limit": 2,
                "e2": e2["progress"], "e3": e3["progress"], "blockers": blockers,
                "older_final_outputs_present": [str(p.relative_to(ROOT)) for p in stale_paths if p.exists()],
                "note": "Only run-grid progress was recorded; no event/onset/RMST calculations or partial composition CSVs were written.",
            }
            report = progress_report(e2, e3, blockers)
        else:
            if args.component == "e2":
                component = e2
                progress_path, report_path = E2_PROGRESS_JSON, E2_PROGRESS_MD
                older = [str(p.relative_to(ROOT)) for p in
                         (E2_COMPLETE_JSON, E2_COMPLETE_PAIRS_CSV, E2_COMPLETE_DYNAMIC_CSV, E2_COMPLETE_MODES_CSV)
                         if p.exists()]
            else:
                component = e3
                progress_path, report_path = E3_PROGRESS_JSON, E3_PROGRESS_MD
                older = [str(p.relative_to(ROOT)) for p in (E3_COMPLETE_JSON, E3_COMPLETE_CSV) if p.exists()]
            progress = {
                "status": "incomplete", "component": args.component, "final_results_written": False,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.executable, "thread_limit": 2,
                args.component: component["progress"], "blockers": blockers,
                "older_component_outputs_present": older,
                "note": f"Only {args.component.upper()} run-grid progress was recorded; no component outcome statistics or partial CSVs were written.",
            }
            report = component_progress_report(args.component, component, blockers)
        RESULTS.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        report_path.write_text(report, encoding="utf-8")
        if args.component == "all":
            print(f"INCOMPLETE: {e2['progress']['record_count']}/{e2['progress'].get('planned_runs')} E2 records; "
                  f"{e3['progress']['record_count']}/{e3['progress'].get('planned_runs')} E3 records.")
        else:
            p = (e2 if args.component == "e2" else e3)["progress"]
            print(f"INCOMPLETE {args.component.upper()}: {p['record_count']}/{p.get('planned_runs')} records; progress only.")
        return
    try:
        e2_final = analyze_e2(e2) if args.component in ("all", "e2") else None
        e1_final = analyze_e1_dynamic(e2) if args.component in ("all", "e2") else None
        e3_final = analyze_e3(e3) if args.component in ("all", "e3") else None
    except Exception as exc:
        if args.component == "all":
            error_json, error_md = PROGRESS_JSON, REPORT_MD
        elif args.component == "e2":
            error_json, error_md = E2_PROGRESS_JSON, E2_PROGRESS_MD
        else:
            error_json, error_md = E3_PROGRESS_JSON, E3_PROGRESS_MD
        failure = {
            "status": "analysis_error", "component": args.component, "final_results_written": False,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "error": f"{type(exc).__name__}: {exc}",
            "e2_manifest": e2.get("manifest_info") if e2 else None,
            "e3_manifest": e3.get("manifest_info") if e3 else None,
        }
        error_json.write_text(json.dumps(failure, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        error_md.write_text("# Follow-up analysis blocked\n\nNo final outputs were written.\n\n" + failure["error"] + "\n", encoding="utf-8")
        raise
    RESULTS.mkdir(parents=True, exist_ok=True)
    base = {"status": "complete", "component": args.component,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.executable, "gpu_used": False, "thread_limit": 2,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES}
    if args.component == "all":
        result = {
            **base,
            "sources": {
                "e2": {"path": str(resolve_path(args.e2)), "sha256": sha256(resolve_path(args.e2)),
                       "manifest_path": e2["manifest_path"], "manifest_sha256": e2["manifest_info"]["actual_sha256"]},
                "e3": {"path": str(resolve_path(args.e3)), "sha256": sha256(resolve_path(args.e3)),
                       "manifest_path": e3["manifest_path"], "manifest_sha256": e3["manifest_info"]["actual_sha256"]},
            },
            "e2": e2_final, "e1_dynamic": e1_final, "e3": e3_final,
            "integrity": {"e2": e2["progress"], "e3": e3["progress"]},
        }
        RESULT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_csv(E2_CSV, e2_final["pair_results"])
        write_csv(E1_CSV, e1_final["anchor_rows"])
        write_csv(E1_MODES_CSV, e1_final["snapshot_rows"])
        write_csv(E3_CSV, e3_final["composition_results"])
        REPORT_MD.write_text(final_report(result), encoding="utf-8")
        print(f"COMPLETE ALL: wrote {RESULT_JSON.relative_to(ROOT)} plus combined report/CSVs")
    elif args.component == "e2":
        result = {
            **base,
            "sources": {"e2": {"path": str(resolve_path(args.e2)), "sha256": sha256(resolve_path(args.e2)),
                                "manifest_path": e2["manifest_path"],
                                "manifest_sha256": e2["manifest_info"]["actual_sha256"]}},
            "e2": e2_final, "e1_dynamic": e1_final,
            "integrity": {"e2": e2["progress"]},
        }
        E2_COMPLETE_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_csv(E2_COMPLETE_PAIRS_CSV, e2_final["pair_results"])
        write_csv(E2_COMPLETE_DYNAMIC_CSV, e1_final["anchor_rows"])
        write_csv(E2_COMPLETE_MODES_CSV, e1_final["snapshot_rows"])
        E2_COMPLETE_MD.write_text(final_report_e2(e2_final, e1_final), encoding="utf-8")
        print(f"COMPLETE E2: wrote {E2_COMPLETE_JSON.relative_to(ROOT)} and E2/E1 CSVs")
    else:
        result = {
            **base,
            "sources": {"e3": {"path": str(resolve_path(args.e3)), "sha256": sha256(resolve_path(args.e3)),
                                "manifest_path": e3["manifest_path"],
                                "manifest_sha256": e3["manifest_info"]["actual_sha256"]}},
            "e3": e3_final,
            "integrity": {"e3": e3["progress"]},
        }
        E3_COMPLETE_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_csv(E3_COMPLETE_CSV, e3_final["composition_results"])
        E3_COMPLETE_MD.write_text(final_report_e3(e3_final), encoding="utf-8")
        print(f"COMPLETE E3: wrote {E3_COMPLETE_JSON.relative_to(ROOT)} and E3 CSV")


if __name__ == "__main__":
    main()

