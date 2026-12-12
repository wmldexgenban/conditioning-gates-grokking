"""Freeze old-data count baselines and validate them on the complete E3 v2 set.

Default invocation is a freeze-only path: it reads old chain/star results and
geometry manifests, never gates_training.json. Pass --evaluate explicitly to
read E3 outcomes after the frozen protocol exists and the complete manifest grid
is available. No training or GPU code is imported.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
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
OLD_DATA = {
    "chain": ROOT / "results/capstone_v3/capstone_v3.json",
    "star": ROOT / "results/capstone_task2/capstone_task2.json",
}
V2_MANIFEST = RESULTS / "gates_design_geometry_v2.json"
E3_TRAINING = RESULTS / "gates_training.json"
PROTOCOL_JSON = RESULTS / "count_baseline_protocol.json"
PROTOCOL_MD = RESULTS / "count_baseline_protocol.md"
EVAL_PROGRESS_JSON = RESULTS / "count_baseline_evaluation_progress.json"
EVAL_PROGRESS_MD = RESULTS / "count_baseline_evaluation_progress.md"
EVAL_JSON = RESULTS / "count_baseline_validation.json"
EVAL_MD = RESULTS / "count_baseline_validation.md"
EVAL_CSV = RESULTS / "count_baseline_validation_compositions.csv"
FEATURES = (
    "min16_input_count",
    "second_min16_input_count",
    "two_smallest16_input_count_sum",
    "min_realizable_conjunction_pattern_count",
    "second_min_realizable_conjunction_pattern_count",
    "two_smallest_realizable_conjunction_pattern_count_sum",
)
SEED = 20261025
WILSON_Z_95 = 1.959963984540054


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def feature_pattern_code(task: str, input_code: int) -> int:
    bits = [(input_code >> j) & 1 for j in range(4)]
    if task == "chain":
        pairs = ((0, 1), (1, 2), (2, 3))
    elif task == "star":
        pairs = ((0, 1), (0, 2), (0, 3))
    else:
        raise ValueError(f"Unknown conjunction topology: {task}")
    outputs = [bits[a] & bits[b] for a, b in pairs]
    return sum(int(v) << j for j, v in enumerate(outputs))


def baseline_protocol_code_sha256() -> str:
    """Stable hash for feature extraction, fitting, and frozen predictions.

    Evaluation/reporting code can be refined after freeze without altering this
    digest; the threshold-selection and frozen-prediction rules cannot.
    """
    names = (
        "feature_pattern_code", "realizable_pattern_codes", "aggregate_conjunction_counts",
        "composition_features", "confusion", "choose_threshold", "validate_development_file",
        "frozen_task_cuts", "fit_task_baselines", "near_boundary_flags",
        "geometry_prediction_rows",
    )
    source = "FEATURES=" + repr(FEATURES) + "\n" + "\n".join(
        inspect.getsource(globals()[name]) for name in names
    )
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def realizable_pattern_codes(task: str) -> list[int]:
    return sorted({feature_pattern_code(task, code) for code in range(16)})


def aggregate_conjunction_counts(counts16: list[int], task: str) -> dict[str, Any]:
    if len(counts16) != 16:
        raise ValueError(f"{task}: expected 16 input-configuration counts")
    agg = [0] * 8
    for code, count in enumerate(counts16):
        agg[feature_pattern_code(task, code)] += int(count)
    realizable = realizable_pattern_codes(task)
    expected_size = 7 if task == "chain" else 8
    if len(realizable) != expected_size:
        raise AssertionError(f"{task}: expected {expected_size} realizable 3-feature patterns, got {realizable}")
    return {
        "all_pattern_counts_by_little_endian_output_code": agg,
        "realizable_pattern_codes": realizable,
        "unrealizable_pattern_codes": sorted(set(range(8)) - set(realizable)),
        "counts_over_realizable_patterns": [agg[i] for i in realizable],
    }


def composition_features(counts16: list[int], task: str) -> tuple[dict[str, int], dict[str, Any]]:
    counts = sorted(int(x) for x in counts16)
    aggregate = aggregate_conjunction_counts(counts16, task)
    agg = sorted(int(x) for x in aggregate["counts_over_realizable_patterns"])
    if len(counts) != 16 or len(agg) != (7 if task == "chain" else 8):
        raise ValueError(f"Invalid feature-count width for {task}")
    values = {
        "min16_input_count": counts[0],
        "second_min16_input_count": counts[1],
        "two_smallest16_input_count_sum": counts[0] + counts[1],
        "min_realizable_conjunction_pattern_count": agg[0],
        "second_min_realizable_conjunction_pattern_count": agg[1],
        "two_smallest_realizable_conjunction_pattern_count_sum": agg[0] + agg[1],
    }
    return values, aggregate


def confusion(labels: list[int], predictions: list[int]) -> dict[str, Any]:
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    n = tp + fp + tn + fn
    classes = sorted(set(labels))
    recalls = []
    if 1 in classes:
        recalls.append(tp / (tp + fn))
    if 0 in classes:
        recalls.append(tn / (tn + fp))
    return {
        "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": (tp + tn) / n if n else None,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "classes_present": classes,
    }


def choose_threshold(values: list[int | float], labels: list[int]) -> dict[str, Any]:
    """Positive prediction is value >= cut. Tie: BA, accuracy, then smaller cut."""
    vals = sorted(set(float(v) for v in values))
    if not vals or len(values) != len(labels):
        raise ValueError("Threshold fit requires equal nonempty values and labels")
    candidates = vals + [vals[-1] + 1.0]
    scored = []
    for cut in candidates:
        pred = [int(float(v) >= cut) for v in values]
        cm = confusion(labels, pred)
        scored.append({
            "threshold": float(cut),
            "balanced_accuracy": float(cm["balanced_accuracy"]),
            "accuracy": float(cm["accuracy"]),
            "confusion": cm,
            "predict_all_positive": all(pred),
            "predict_all_negative": not any(pred),
        })
    best_ba = max(x["balanced_accuracy"] for x in scored)
    tied_ba = [x for x in scored if abs(x["balanced_accuracy"] - best_ba) <= 1e-12]
    best_acc = max(x["accuracy"] for x in tied_ba)
    tied_acc = [x for x in tied_ba if abs(x["accuracy"] - best_acc) <= 1e-12]
    chosen = min(tied_acc, key=lambda x: x["threshold"])
    return {
        **chosen,
        "candidate_count": len(candidates),
        "tie_break": "max balanced accuracy; then max accuracy; then smallest threshold",
        "balanced_accuracy_definition": "mean recall over classes present in the calibration labels",
        "all_candidate_scores": scored,
    }


def wilson_interval(k: int, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p, z2 = k / n, z * z
    den = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def km_rmst(records: list[dict[str, Any]], tau: float) -> float:
    obs = []
    for row in records:
        event = int(row["event"])
        if event == 1 and row.get("onset") is not None:
            obs.append((min(float(row["onset"]), tau), 1))
        else:
            obs.append((min(float(row.get("max_step", row["budget"])), tau), 0))
    survival, previous, area = 1.0, 0.0, 0.0
    for t in sorted({t for t, _ in obs}):
        area += survival * max(0.0, t - previous)
        if t >= tau:
            previous = tau
            break
        risk = sum(tt >= t for tt, _ in obs)
        events = sum(e for tt, e in obs if tt == t)
        if risk and events:
            survival *= 1.0 - events / risk
        previous = t
    if previous < tau:
        area += survival * (tau - previous)
    return min(max(float(area), 0.0), tau)


def rank_corr(x: list[float], y: list[float]) -> float | None:
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    if len(xa) < 3 or len(ya) < 3 or np.ptp(xa) == 0 or np.ptp(ya) == 0:
        return None
    rx, ry = rankdata(xa).astype(float), rankdata(ya).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float(rx @ rx) * float(ry @ ry))
    return float(rx @ ry / den) if den else None


def near_boundary_flags(designs: list[dict[str, Any]]) -> tuple[dict[tuple[str, int, str], bool], str]:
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
        return flags, "explicit frozen manifest label"
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in designs:
        if str(d.get("role")) == "primary":
            by_task[str(d["task"])].append(d)
    for rows in by_task.values():
        ratios = []
        for d in rows:
            threshold = d.get("conditioning_threshold")
            if threshold is not None and float(threshold) != 0:
                ratios.append((float(d["conditioning"]) / float(threshold), d))
        below = [x for x in ratios if x[0] < 1]
        above = [x for x in ratios if x[0] > 1]
        exact = [x for x in ratios if x[0] == 1]
        chosen = ([max(below, key=lambda x: x[0])[1]] if below else [])
        chosen += ([min(above, key=lambda x: x[0])[1]] if above else [])
        chosen += [d for _, d in exact]
        for d in chosen:
            flags[(str(d["task"]), int(d["cid"]), str(d["role"]))] = True
    return flags, "closest primary point on each side of each topology's own frozen lambda threshold"


def validate_development_file(task: str, path: Path) -> dict[str, Any]:
    data = read_json(path)
    compositions = data["compositions"]
    records = data["records"]
    if len(compositions) != 30 or int(data.get("seeds", 0)) != 8:
        raise ValueError(f"{task} development data is not 30 compositions × 8 seeds")
    by_cid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cid[int(r["cid"])].append(r)
    if len(records) != 240 or set(by_cid) != {int(c["cid"]) for c in compositions}:
        raise ValueError(f"{task} development run grid is not complete")
    rows = []
    for comp in compositions:
        cid = int(comp["cid"])
        counts16 = [int(x) for x in comp["counts"]]
        if len(counts16) != 16 or sum(counts16) != int(data["train_size"]):
            raise ValueError(f"{task} cid={cid} has invalid 16-cell count vector")
        rr = by_cid[cid]
        if len(rr) != 8 or {int(x["seed"]) for x in rr} != set(range(8)):
            raise ValueError(f"{task} cid={cid} seed grid incomplete")
        labels = [int(x["event"]) for x in rr]
        if any(y not in (0, 1) for y in labels):
            raise ValueError(f"{task} cid={cid} has nonbinary event")
        if any((int(x["event"]) == 1) != (x.get("onset") is not None) for x in rr):
            raise ValueError(f"{task} cid={cid} event/onset inconsistent")
        features, aggregate = composition_features(counts16, task)
        p = np.asarray(counts16, dtype=float) / sum(counts16)
        expected_cov = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))) / 16)
        if abs(expected_cov - float(comp["coverage"])) > 1e-10:
            raise ValueError(f"{task} cid={cid} stored coverage mismatches its counts")
        rows.append({
            "task": task, "cid": cid, "counts16": counts16,
            "conditioning": float(comp["conditioning"]), "coverage": float(comp["coverage"]),
            "any_seed_event": int(any(labels)), "n_events": sum(labels), "n_seeds": len(rr),
            "features": features, "aggregate": aggregate,
        })
    return {"data": data, "rows": rows}


def frozen_task_cuts(manifest: dict[str, Any], task: str) -> tuple[float, float, float, float]:
    rows = [d for d in manifest["task_designs"] if str(d["task"]) == task and str(d["role"]) == "primary"]
    covs = sorted(set(float(d["coverage_threshold"]) for d in rows))
    lambdas = sorted(set(float(d["conditioning_threshold"]) for d in rows))
    if len(covs) != 1 or len(lambdas) != 1:
        raise ValueError(f"{task} v2 manifest has nonunique coverage/lambda thresholds")
    return covs[0], lambdas[0], float(rows[0]["weight_decay"]), float(rows[0]["steps"])


def fit_task_baselines(task: str, dev: dict[str, Any], v2: dict[str, Any]) -> dict[str, Any]:
    cov_cut, lambda_cut, wd, budget = frozen_task_cuts(v2, task)
    all_rows = dev["rows"]
    eligible = [r for r in all_rows if r["coverage"] >= cov_cut]
    if not eligible:
        raise ValueError(f"{task} has no old development compositions above frozen coverage gate")
    labels = [int(r["any_seed_event"]) for r in eligible]
    if set(labels) != {0, 1}:
        raise ValueError(f"{task} eligible development labels must contain both any-seed classes")
    fits = {}
    for feature in FEATURES:
        values = [int(r["features"][feature]) for r in eligible]
        fits[feature] = choose_threshold(values, labels)
    lambda_pred = [int(r["conditioning"] >= lambda_cut) for r in eligible]
    lambda_dev = confusion(labels, lambda_pred)
    calibration_rows = []
    for row in eligible:
        preds = {name: int(row["features"][name] >= fits[name]["threshold"]) for name in FEATURES}
        calibration_rows.append({
            "cid": row["cid"], "coverage": row["coverage"], "any_seed_event": row["any_seed_event"],
            "conditioning": row["conditioning"], "lambda_prediction": int(row["conditioning"] >= lambda_cut),
            "features": row["features"], "count_predictions": preds,
        })
    return {
        "task": task,
        "old_development_compositions": len(all_rows),
        "coverage_threshold_from_v2_manifest": cov_cut,
        "lambda_cut_from_v2_manifest": lambda_cut,
        "weight_decay": wd, "budget": budget,
        "calibration_n_compositions": len(eligible),
        "calibration_n_runs": sum(r["n_seeds"] for r in eligible),
        "calibration_any_seed_positive": sum(labels),
        "calibration_any_seed_negative": len(labels) - sum(labels),
        "lambda_cut_reference_performance": lambda_dev,
        "count_baseline_thresholds": fits,
        "calibration_rows": calibration_rows,
        "calibration_budget_statement": "Each count baseline fits one monotone scalar cut on exactly the same old coverage-eligible compositions and any-seed labels; lambda cut is held at the v2 manifest value and is not refit.",
    }


def geometry_prediction_rows(manifest: dict[str, Any], task_models: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[tuple[str, int, str], bool], str]:
    designs = manifest["task_designs"]
    near_flags, near_basis = near_boundary_flags(designs)
    out = []
    for d in designs:
        task = str(d["task"])
        key = (task, int(d["cid"]), str(d["role"]))
        features, aggregate = composition_features([int(x) for x in d["counts"]], task)
        tm = task_models[task]
        raw_lambda_prediction = int(float(d["conditioning"]) >= tm["lambda_cut_from_v2_manifest"])
        frozen_prediction = d.get("predicted_any_seed_event")
        if str(d["role"]) == "primary":
            if frozen_prediction is None:
                raise ValueError(f"{task} cid={d['cid']} primary lacks frozen lambda-cut prediction")
            if raw_lambda_prediction != int(bool(frozen_prediction)):
                raise ValueError(f"{task} cid={d['cid']} primary lambda score disagrees with frozen manifest prediction")
        predictions = {"lambda_cut_score": raw_lambda_prediction}
        for feature in FEATURES:
            predictions[feature] = int(features[feature] >= tm["count_baseline_thresholds"][feature]["threshold"])
        out.append({
            "task": task, "cid": int(d["cid"]), "role": str(d["role"]),
            "coverage": float(d["coverage"]), "coverage_threshold": float(d["coverage_threshold"]),
            "conditioning": float(d["conditioning"]), "conditioning_threshold": float(d["conditioning_threshold"]),
            "conditioning_ratio_to_lambda_cut": float(d["conditioning"]) / float(tm["lambda_cut_from_v2_manifest"]),
            "weight_decay": float(d["weight_decay"]), "budget": int(d["steps"]),
            "counts16": [int(x) for x in d["counts"]],
            "count_features": features,
            "aggregate_feature_pattern_counts": aggregate,
            "manifest_predicted_any_seed_event": frozen_prediction,
            "lambda_cut_score_prediction": raw_lambda_prediction,
            "frozen_predictions": predictions,
            "near_boundary": near_flags[key], "near_boundary_basis": near_basis,
        })
    return out, near_flags, near_basis


def freeze_protocol() -> dict[str, Any]:
    old = {task: validate_development_file(task, path) for task, path in OLD_DATA.items()}
    v2 = read_json(V2_MANIFEST)
    task_models = {task: fit_task_baselines(task, old[task], v2) for task in ("chain", "star")}
    frozen_rows, _, near_basis = geometry_prediction_rows(v2, task_models)
    source_paths = {
        "chain_old_development": OLD_DATA["chain"],
        "star_old_development": OLD_DATA["star"],
        "e3_v2_geometry_manifest": V2_MANIFEST,
        "chain_feature_source": ROOT / "src/composition_task.py",
        "star_feature_source": ROOT / "src/composition_task2.py",
    }
    protocol = {
        "protocol_version": "count-baseline-v1",
        "status": "frozen_before_e3_outcome_evaluation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_command": "python rebuttal/analysis/count_baseline_validation.py",
        "calibration": {
            "development_set": "old chain/star 30-composition capstone results only",
            "coverage_filter": "coverage >= task-specific coverage_threshold read from gates_design_geometry_v2.json",
            "outcome": "any event among the eight init seeds for the composition",
            "direction": "higher count feature predicts any-seed event",
            "fit": "single scalar threshold per feature, positive iff feature >= cut",
            "tie_break": "maximize balanced accuracy, then accuracy, then choose smaller cut",
            "allow_constant_class_predictions": True,
            "balanced_accuracy_definition": "mean recall over the classes present in the calibration labels",
            "same_calibration_budget": "all six count baselines use the exact same eligible composition rows as the frozen lambda cutoff reference; lambda cutoff remains fixed from the v2 geometry manifest",
        },
        "feature_definitions": {
            "min16_input_count": "minimum of the 16 training counts over four-bit signal input configurations",
            "second_min16_input_count": "second order statistic of the same 16 counts, ties included",
            "two_smallest16_input_count_sum": "sum of the two smallest input-configuration counts",
            "min_realizable_conjunction_pattern_count": "minimum aggregate count over distinct realizable 3-bit conjunction-output patterns; structural impossible patterns excluded",
            "second_min_realizable_conjunction_pattern_count": "second order statistic over realizable conjunction-output patterns",
            "two_smallest_realizable_conjunction_pattern_count_sum": "sum of the two smallest aggregate counts over realizable conjunction-output patterns",
            "input_pattern_code_order": "little-endian four-bit signal configuration code used by build_from_config_counts",
            "conjunction_pattern_code_order": "little-endian conjunction-output bit order as declared in each task module",
        },
        "task_definitions": {
            "chain": {
                "conjunctions": [[0, 1], [1, 2], [2, 3]],
                "realizable_pattern_count": 7,
                "unrealizable_conjunction_pattern_codes": sorted(set(range(8)) - set(realizable_pattern_codes("chain"))),
            },
            "star": {
                "conjunctions": [[0, 1], [0, 2], [0, 3]],
                "realizable_pattern_count": 8,
                "unrealizable_conjunction_pattern_codes": [],
            },
        },
        "frozen_lambda_reference": {
            task: {
                "conditioning_threshold": task_models[task]["lambda_cut_from_v2_manifest"],
                "coverage_threshold": task_models[task]["coverage_threshold_from_v2_manifest"],
                "source_manifest": str(V2_MANIFEST.relative_to(ROOT)),
            } for task in ("chain", "star")
        },
        "development_calibration_by_task": task_models,
        "e3_v2_frozen_geometry_predictions": frozen_rows,
        "near_boundary_basis": near_basis,
        "sources": {
            name: {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
            for name, path in source_paths.items()
        },
        "gates_design_geometry_v2_sha256": digest(V2_MANIFEST),
        "analysis_code_path": str(Path(__file__).resolve().relative_to(ROOT)),
        "analysis_code_sha256": digest(Path(__file__).resolve()),
        "baseline_protocol_code_sha256": baseline_protocol_code_sha256(),
        "outcome_firewall": {
            "e3_training_results_read_during_freeze": False,
            "e3_training_path": str(E3_TRAINING.relative_to(ROOT)),
            "evaluation_only_flag": "--evaluate",
        },
    }
    return protocol


def protocol_markdown(p: dict[str, Any]) -> str:
    lines = [
        "# Frozen chain/star count baselines", "",
        "This protocol was frozen from old development results and the E3 v2 geometry manifest. No E3 training outcome file was read. All six count rules are one-threshold monotone any-seed baselines with the same high-coverage calibration rows as the frozen lambda-cut reference.", "",
        f"Created {p['created_utc']}. E3 v2 manifest SHA-256: {p['gates_design_geometry_v2_sha256']}. Script SHA-256 at freeze: {p['analysis_code_sha256']}; frozen feature/calibration/prediction logic SHA-256: {p['baseline_protocol_code_sha256']}.", "",
        "| Task | Old compositions | Coverage-eligible calibration n | Any-seed positive/negative | Frozen lambda cut | Lambda development BA/accuracy |", "|---|---:|---:|---:|---:|---:|",
    ]
    for task, m in p["development_calibration_by_task"].items():
        l = m["lambda_cut_reference_performance"]
        lines.append(f"| {task} | {m['old_development_compositions']} | {m['calibration_n_compositions']} | {m['calibration_any_seed_positive']}/{m['calibration_any_seed_negative']} | {m['lambda_cut_from_v2_manifest']} | {l['balanced_accuracy']:.3f}/{l['accuracy']:.3f} |")
    lines += ["", "## Fitted count thresholds", ""]
    for task, m in p["development_calibration_by_task"].items():
        lines += [f"### {task}", "", "| Baseline | Threshold | BA | Accuracy | TP/FP/TN/FN |", "|---|---:|---:|---:|---:|"]
        for feature in FEATURES:
            fit = m["count_baseline_thresholds"][feature]
            cm = fit["confusion"]
            lines.append(f"| {feature} | {fit['threshold']} | {fit['balanced_accuracy']:.3f} | {fit['accuracy']:.3f} | {cm['tp']}/{cm['fp']}/{cm['tn']}/{cm['fn']} |")
        lines.append("")
    lines += [
        "## Aggregate-pattern definition", "",
        "Input counts are grouped by the three conjunction outputs obtained for each of the 16 signal configurations. Chain has 7 realizable patterns; its impossible code is excluded before minimum/second-minimum/two-tail computation. Star has 8 realizable patterns. Feature-bit order follows the frozen task source.",
        "", "## Frozen evaluation predictions", "",
        f"The v2 geometry manifest contains {len(p['e3_v2_frozen_geometry_predictions'])} groups (12 primary and 4 below-coverage controls per task). The JSON freezes all six count predictions and raw lambda-cut scores; manifest any-seed predictions are defined for primary rows and null for below-coverage controls. Near-boundary basis: {p['near_boundary_basis']}.",
        "", "## Evaluation", "",
        "After gates_training.json contains the complete manifest-matched 32 groups × 8 seeds, run: python rebuttal/analysis/count_baseline_validation.py --evaluate. Evaluation reports every baseline per topology; it never selects a winner after reading E3 outcomes. The two tasks, weight-decay settings, and budgets remain separate.",
        "",
    ]
    return "\n".join(lines)


def any_seed_confusion(labels: list[int], preds: list[int]) -> dict[str, Any]:
    tp = sum(y == 1 and q == 1 for y, q in zip(labels, preds))
    fp = sum(y == 0 and q == 1 for y, q in zip(labels, preds))
    tn = sum(y == 0 and q == 0 for y, q in zip(labels, preds))
    fn = sum(y == 1 and q == 0 for y, q in zip(labels, preds))
    n = len(labels)
    recalls = []
    if tp + fn: recalls.append(tp / (tp + fn))
    if tn + fp: recalls.append(tn / (tn + fp))
    return {"n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": (tp + tn) / n if n else None,
            "balanced_accuracy": float(np.mean(recalls)) if recalls else None}


def evaluate_grid(protocol: dict[str, Any], training_path: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    # This function is called only with --evaluate. It is the only code path
    # that reads new E3 outcomes.
    progress = {"path": str(training_path), "state": "missing", "record_count": 0,
                "planned_runs": None, "completed_runs": None, "status": None}
    if not training_path.is_file():
        return None, progress
    try:
        data = read_json(training_path)
    except Exception as exc:
        progress.update(state="unreadable", error=f"{type(exc).__name__}: {exc}")
        return None, progress
    rows = data.get("records", [])
    progress.update(state="incomplete", record_count=len(rows),
                    planned_runs=data.get("planned_runs"), completed_runs=data.get("completed_runs"),
                    status=data.get("status"))
    manifest_path = Path(protocol["sources"]["e3_v2_geometry_manifest"]["path"])
    manifest_path = resolve_path(manifest_path)
    if not manifest_path.is_file() or digest(manifest_path) != protocol["gates_design_geometry_v2_sha256"]:
        progress.update(state="manifest_mismatch")
        return None, progress
    manifest = read_json(manifest_path)
    expected_manifest_path = data.get("manifest") or data.get("manifest_path")
    if expected_manifest_path and digest(resolve_path(expected_manifest_path)) != protocol["gates_design_geometry_v2_sha256"]:
        progress.update(state="manifest_mismatch")
        return None, progress
    if data.get("manifest_sha256") and str(data["manifest_sha256"]).lower() != protocol["gates_design_geometry_v2_sha256"].lower():
        progress.update(state="manifest_mismatch")
        return None, progress
    seeds = [int(x) for x in manifest["init_seeds"]]
    designs = manifest["task_designs"]
    design_by = {(str(d["task"]), int(d["cid"]), str(d["role"])): d for d in designs}
    expected = {(str(d["task"]), int(d["cid"]), str(d["role"]), s)
                for d in designs for s in seeds}
    seen = Counter()
    invalid = 0
    for r in rows:
        try: key = (str(r["task"]), int(r["cid"]), str(r["role"]), int(r["seed"]))
        except (KeyError, TypeError, ValueError):
            invalid += 1; continue
        seen[key] += 1
    missing = expected - set(seen)
    unexpected = set(seen) - expected
    duplicates = [k for k, n in seen.items() if n > 1]
    blockers = []
    if missing or unexpected or duplicates or invalid:
        blockers.append("E3 run grid incomplete/duplicate/unexpected")
    if int(data.get("planned_runs", -1)) != len(expected) or int(data.get("completed_runs", -1)) != len(expected):
        blockers.append("E3 run counters differ from complete manifest grid")
    if str(data.get("status", "")).lower() not in {"complete", "completed", "done", "success"}:
        blockers.append("E3 training status is not complete")
    invalid_records = []
    for r in rows:
        try:
            key = (str(r["task"]), int(r["cid"]), str(r["role"]))
            d = design_by[key]
            event = int(r["event"])
            onset = r.get("onset")
            budget = int(r["budget"])
            expected_pred = d.get("predicted_any_seed_event")
            row_pred = r.get("predicted_any_seed_event")
            bad = event not in (0, 1) or ((event == 1) != (onset is not None))
            bad = bad or budget != int(d.get("steps", budget))
            if event == 1 and onset is not None:
                bad = bad or float(onset) > budget
            history = r.get("history")
            eval_steps = history.get("eval_steps") if isinstance(history, dict) else None
            if not isinstance(eval_steps, list) or not eval_steps:
                bad = True
            elif event == 0:
                bad = bad or int(eval_steps[-1]) != budget
            elif onset is not None:
                bad = bad or float(onset) > int(eval_steps[-1])
            if "conditioning_threshold" in d and "conditioning_threshold" in r:
                bad = bad or abs(float(r["conditioning_threshold"]) - float(d["conditioning_threshold"])) > 1e-12
            if "predicted_any_seed_event" not in r or row_pred != expected_pred:
                bad = True
            if bad:
                invalid_records.append(r.get("key", list(key) + [r.get("seed")]))
        except (KeyError, TypeError, ValueError):
            invalid_records.append(r.get("key", "invalid-record"))
    if invalid_records:
        blockers.append("E3 record event/budget/frozen-threshold fields mismatch manifest")
    if blockers:
        progress.update(state="incomplete", missing_runs=len(missing),
                        unexpected_runs=len(unexpected), duplicate_keys=len(duplicates),
                        invalid_keys=invalid, invalid_records=invalid_records, blockers=blockers)
        return None, progress
    progress["state"] = "complete"
    return {"data": data, "manifest": manifest, "records": rows}, progress


def evaluate_protocol(protocol: dict[str, Any], grid: dict[str, Any]) -> dict[str, Any]:
    record_map: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in grid["records"]:
        record_map[(str(r["task"]), int(r["cid"]), str(r["role"]))].append(r)
    geom_rows = protocol["e3_v2_frozen_geometry_predictions"]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_comps = []
    predictor_names = ["lambda_cut_score", *FEATURES]
    for d in geom_rows:
        key = (d["task"], int(d["cid"]), d["role"])
        rs = sorted(record_map[key], key=lambda r: int(r["seed"]))
        events = sum(int(r["event"]) for r in rs)
        n = len(rs)
        rate = events / n
        lo, hi = wilson_interval(events, n)
        budget = float(d["budget"])
        rmst = km_rmst(rs, budget)
        row = {
            "task": d["task"], "cid": d["cid"], "role": d["role"],
            "n_seeds": n, "n_events": events, "event_rate": rate,
            "event_rate_wilson95_low": lo, "event_rate_wilson95_high": hi,
            "any_seed_event": int(bool(events)), "rmst_steps": rmst,
            "coverage": d["coverage"], "coverage_threshold": d["coverage_threshold"],
            "conditioning": d["conditioning"], "lambda_threshold": d["conditioning_threshold"],
            "weight_decay": d["weight_decay"], "budget": d["budget"],
            "near_boundary": bool(d["near_boundary"]),
            "manifest_predicted_any_seed_event": d.get("manifest_predicted_any_seed_event"),
            **d["count_features"],
            **{f"pred_{name}": int(d["frozen_predictions"][name]) for name in predictor_names},
        }
        all_comps.append(row)
        by_task[d["task"]].append(row)
    per_task = []
    for task, rows in sorted(by_task.items()):
        primary = [r for r in rows if r["role"] == "primary"]
        controls = [r for r in rows if r["role"] == "below_coverage_control"]
        labels = [int(r["any_seed_event"]) for r in primary]
        prediction_summaries = {}
        for name in predictor_names:
            pred = [int(r[f"pred_{name}"]) for r in primary]
            prediction_summaries[name] = any_seed_confusion(labels, pred)
        near = [r for r in primary if r["near_boundary"]]
        near_labels = [int(r["any_seed_event"]) for r in near]
        near_summaries = {
            name: any_seed_confusion(near_labels, [int(r[f"pred_{name}"]) for r in near])
            for name in predictor_names
        }
        values = {
            "lambda_cut_score": [float(r["conditioning"]) for r in primary],
            **{name: [float(r[name]) for r in primary] for name in FEATURES},
        }
        continuous = {
            name: {
                "n_primary_compositions": len(primary),
                "spearman_event_rate": rank_corr(x, [float(r["event_rate"]) for r in primary]),
                "spearman_rmst": rank_corr(x, [float(r["rmst_steps"]) for r in primary]),
            } for name, x in values.items()
        }
        controls_summary = [
            {"cid": r["cid"], "event_rate": r["event_rate"],
             "wilson95": [r["event_rate_wilson95_low"], r["event_rate_wilson95_high"]],
             "any_seed_event": r["any_seed_event"],
             "baseline_scores": {name: r[f"pred_{name}"] for name in predictor_names},
             "manifest_predicted_any_seed_event": r.get("manifest_predicted_any_seed_event")}
            for r in controls
        ]
        per_task.append({
            "task": task, "weight_decay": rows[0]["weight_decay"], "budget": rows[0]["budget"],
            "n_primary": len(primary), "n_controls": len(controls),
            "primary_any_seed_confusion": prediction_summaries,
            "near_boundary_n": len(near), "near_boundary_cids": [r["cid"] for r in near],
            "near_boundary_confusion": near_summaries,
            "continuous_score_rankings": continuous,
            "below_coverage_controls": controls_summary,
        })
    return {
        "component": "E3 count-baseline validation",
        "n_groups": len(all_comps), "n_runs": sum(r["n_seeds"] for r in all_comps),
        "manifest_path": protocol["sources"]["e3_v2_geometry_manifest"]["path"],
        "manifest_sha256": protocol["gates_design_geometry_v2_sha256"],
        "per_task": per_task, "composition_results": all_comps,
        "all_baselines_reported": predictor_names,
        "no_threshold_refit_on_e3": True,
    }


def evaluation_progress_report(progress: dict[str, Any]) -> str:
    return (
        "# Count-baseline evaluation progress\n\n"
        "E3 outcomes were not summarized because the frozen manifest-matched run grid is incomplete or invalid.\n\n"
        f"- Status: {progress.get('state')}\n"
        f"- Records: {progress.get('record_count')} / {progress.get('planned_runs')}\n"
        f"- Completed counter: {progress.get('completed_runs')}\n"
        f"- Blockers: {progress.get('blockers')}\n"
    )


def evaluation_report(protocol: dict[str, Any], result: dict[str, Any]) -> str:
    lines = [
        "# Frozen count-baseline evaluation", "",
        f"Frozen before E3 outcome evaluation. Protocol SHA-256 inputs include old development data and the E3 v2 geometry manifest. New outcomes were used only to evaluate the frozen predictions; no cutoff was refit. E3 manifest SHA-256: {result['manifest_sha256']}.",
        "", "Confusion / continuous ranking use only the 12 high-coverage primary compositions per topology. Four below-coverage controls per topology are listed separately with per-composition Wilson intervals. Tasks, budgets, and weight decay are never pooled.",
        "The lambda_cut_score is raw conditioning >= frozen cutoff; on primary groups it matches the manifest any-seed prediction. The manifest leaves that prediction null for below-coverage controls, so their lambda score is shown only as an out-of-domain comparator, never as a frozen gate label.",
    ]
    for task in result["per_task"]:
        lines += ["", f"## {task['task']} (WD={task['weight_decay']}, budget={task['budget']})", "",
                  f"Primary n={task['n_primary']}; controls n={task['n_controls']}; near-boundary primary n={task['near_boundary_n']} (cids={task['near_boundary_cids']}).",
                  "", "| Predictor | TP/FP/TN/FN | Accuracy | Balanced accuracy | Event-rate rho | RMST rho |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name in result["all_baselines_reported"]:
            cm = task["primary_any_seed_confusion"][name]
            cont = task["continuous_score_rankings"][name]
            lines.append(f"| {name} | {cm['tp']}/{cm['fp']}/{cm['tn']}/{cm['fn']} | {cm['accuracy']} | {cm['balanced_accuracy']} | {cont['spearman_event_rate']} | {cont['spearman_rmst']} |")
        lines += ["", f"Near-boundary confusion by predictor: {task['near_boundary_confusion']}",
                  "", "Below-coverage controls (separate, no threshold reinterpretation):"]
        for r in task["below_coverage_controls"]:
            lines.append(f"- cid {r['cid']}: event rate {r['event_rate']:.3f}, Wilson95={r['wilson95']}, any-seed={r['any_seed_event']}, baseline scores={r['baseline_scores']}, manifest any-seed prediction={r['manifest_predicted_any_seed_event']}.")
    lines += ["", "All six count baselines are reported side by side. These tests evaluate the frozen thresholds on 12 primary compositions per topology; they do not support a claim that lambda beats every count function unless the per-task evidence directly does so.", ""]
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def self_check():
    # Ensure pattern aggregation excludes only structurally impossible chain codes.
    assert len(realizable_pattern_codes("chain")) == 7
    assert sorted(set(range(8)) - set(realizable_pattern_codes("chain"))) == [5]
    assert realizable_pattern_codes("star") == list(range(8))
    assert choose_threshold([1, 2, 2, 3], [0, 0, 1, 1])["threshold"] in (2.0, 3.0, 4.0)
    # Deterministic tie rule on an all-tied feature chooses the smaller cut.
    fitted = choose_threshold([1, 1, 1, 1], [0, 1, 0, 1])
    assert fitted["threshold"] == 1.0
    # Event endpoints and Wilson endpoints.
    assert km_rmst([{"event": 0, "onset": None, "budget": 100, "max_step": 100}], 100) == 100
    assert km_rmst([{"event": 1, "onset": 20, "budget": 100, "max_step": 40}], 100) == 20
    lo0, hi0 = wilson_interval(0, 8)
    lo8, hi8 = wilson_interval(8, 8)
    assert lo0 == 0 and hi0 < 1 and lo8 > 0 and hi8 == 1
    if PROTOCOL_JSON.is_file():
        frozen = read_json(PROTOCOL_JSON)
        assert frozen.get("baseline_protocol_code_sha256") == baseline_protocol_code_sha256()
    print("count-baseline synthetic checks passed; no E3 outcome file read")


def freeze_mode():
    if PROTOCOL_JSON.exists():
        existing = read_json(PROTOCOL_JSON)
        print("Protocol already exists; it was not rewritten.")
        print("status:", existing.get("status"), "script SHA:", existing.get("analysis_code_sha256"))
        print("Use --evaluate only after the full manifest-matched E3 grid is complete.")
        return
    protocol = freeze_protocol()
    RESULTS.mkdir(parents=True, exist_ok=True)
    PROTOCOL_JSON.write_text(json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    PROTOCOL_MD.write_text(protocol_markdown(protocol), encoding="utf-8")
    print("FROZEN:", PROTOCOL_JSON.relative_to(ROOT), PROTOCOL_MD.relative_to(ROOT))
    for task, model in protocol["development_calibration_by_task"].items():
        print(task, "eligible", model["calibration_n_compositions"], "lambda cut", model["lambda_cut_from_v2_manifest"])
        print({name: fit["threshold"] for name, fit in model["count_baseline_thresholds"].items()})


def evaluate_mode() -> None:
    if not PROTOCOL_JSON.is_file():
        progress = {"status": "protocol_missing", "final_results_written": False}
        EVAL_PROGRESS_JSON.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
        EVAL_PROGRESS_MD.write_text("# Count-baseline evaluation blocked\n\nFreeze count_baseline_protocol.json first.\n", encoding="utf-8")
        return
    protocol = read_json(PROTOCOL_JSON)
    protocol_code_hash = baseline_protocol_code_sha256()
    if protocol_code_hash != protocol.get("baseline_protocol_code_sha256"):
        progress = {"status": "code_hash_mismatch", "final_results_written": False,
                    "frozen_protocol_code_sha256": protocol.get("baseline_protocol_code_sha256"),
                    "current_protocol_code_sha256": protocol_code_hash}
        EVAL_PROGRESS_JSON.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
        EVAL_PROGRESS_MD.write_text("# Count-baseline evaluation blocked\n\nScript SHA-256 differs from the frozen protocol; no outcomes were summarized.\n", encoding="utf-8")
        return
    # Verify all frozen source bytes before opening the new outcome file.
    for name, src in protocol["sources"].items():
        p = resolve_path(src["path"])
        if not p.is_file() or digest(p) != src["sha256"]:
            progress = {"status": "frozen_source_hash_mismatch", "source": name, "final_results_written": False}
            EVAL_PROGRESS_JSON.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            EVAL_PROGRESS_MD.write_text("# Count-baseline evaluation blocked\n\nA frozen source hash changed; no E3 outcomes were summarized.\n", encoding="utf-8")
            return
    # Only --evaluate reaches this read of gates_training.json. Keep path-based
    # loading inside evaluate_grid so its missing/unreadable guards are used.
    grid, progress = evaluate_grid(protocol, E3_TRAINING)
    if grid is None:
        EVAL_PROGRESS_JSON.write_text(json.dumps({"status": "incomplete", "final_results_written": False, **progress},
                                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        EVAL_PROGRESS_MD.write_text(evaluation_progress_report(progress), encoding="utf-8")
        print("E3 incomplete; progress only:", progress.get("state"), progress.get("record_count"))
        return
    result = evaluate_protocol(protocol, grid)
    result["protocol_sha256"] = digest(PROTOCOL_JSON)
    result["training_sha256"] = digest(E3_TRAINING)
    result["analysis_code_sha256_at_evaluation"] = digest(Path(__file__).resolve())
    EVAL_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(EVAL_CSV, result["composition_results"])
    EVAL_MD.write_text(evaluation_report(protocol, result), encoding="utf-8")
    print("EVALUATED:", EVAL_JSON.relative_to(ROOT), EVAL_CSV.relative_to(ROOT), EVAL_MD.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evaluate", action="store_true",
                    help="explicitly read gates_training.json after protocol freeze; default only freezes old-data thresholds")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        self_check()
        return
    if "all-in-rag" not in sys.executable.lower():
        raise RuntimeError(f"Activate conda environment all-in-rag first; active Python: {sys.executable}")
    if args.evaluate:
        evaluate_mode()
    else:
        freeze_mode()


if __name__ == "__main__":
    main()

