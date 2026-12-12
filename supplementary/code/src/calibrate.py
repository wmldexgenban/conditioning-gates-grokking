from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.common import GroupDataset, GroupSpec, read_json, write_json
from src.group_tasks import build_full_dataset, sample_full_rank_subset
from src.onset import detect_onset
from src.score import (
    DEFAULT_EXCITATION_MODE,
    calibrated_capacity,
    calibration_lambda_offset,
    capacity_shape,
    combined_excitation,
    excitation,
    pair_excitation,
)
from src.train_grok import TransformerConfig, train_model


CALIBRATION_BUNDLE_VERSION = 4
CALIBRATION_RECORD_SCHEMA_VERSION = 3
CAPACITY_PROXY_VERSION = "token_sharing_kernel_equal_blocks_v2"


@dataclass(frozen=True)
class CompositionSpec:
    """A certificate-constrained graded composition design point."""

    axis: str
    skew: float

    @property
    def name(self) -> str:
        return f"fullrank_{self.axis}_s{self.skew:g}"

    def to_dict(self) -> dict[str, Any]:
        return {"axis": self.axis, "skew": self.skew}

    @classmethod
    def from_config(cls, payload: "CompositionSpec | dict[str, Any] | str") -> "CompositionSpec":
        if isinstance(payload, CompositionSpec):
            return payload
        if isinstance(payload, dict):
            return cls(axis=str(payload["axis"]), skew=float(payload["skew"]))
        axis, _, skew = str(payload).partition(":")
        return cls(axis=axis, skew=float(skew))


@dataclass
class CalibrationRecord:
    modulus: int
    lam: float
    composition: str
    axis: str
    skew: float
    subset_seed: int
    init_seed: int
    proxy_excitation_output: float
    proxy_excitation_pair: float
    proxy_capacity: float
    measured_weight_norm: float
    memorization_step: int
    memorization_censored: bool
    onset_step: int
    onset_censored: bool
    train_acc: float
    test_acc: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "modulus": self.modulus,
            "lambda": self.lam,
            "composition": self.composition,
            "axis": self.axis,
            "skew": self.skew,
            "subset_seed": self.subset_seed,
            "init_seed": self.init_seed,
            "proxy_excitation_output": self.proxy_excitation_output,
            "proxy_excitation_pair": self.proxy_excitation_pair,
            "proxy_capacity": self.proxy_capacity,
            "measured_weight_norm": self.measured_weight_norm,
            "memorization_step": self.memorization_step,
            "memorization_censored": self.memorization_censored,
            "onset_step": self.onset_step,
            "onset_censored": self.onset_censored,
            "train_acc": self.train_acc,
            "test_acc": self.test_acc,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CalibrationRecord":
        payload = dict(payload)
        payload["lam"] = payload.pop("lambda")
        return cls(**payload)


def run_capacity_calibration(
    dev_groups: list[GroupSpec],
    lambdas: list[float],
    design_points: list[CompositionSpec],
    train_fraction: float,
    trainer_config: TransformerConfig,
    subset_seeds: list[int],
    init_seeds: list[int],
    onset_threshold: float = 0.95,
    onset_window: int = 3,
    memorization_threshold: float = 0.99,
    memorization_window: int = 2,
    existing_records: list[CalibrationRecord] | None = None,
    progress_callback: Callable[[list[CalibrationRecord]], None] | None = None,
) -> list[CalibrationRecord]:
    records = list(existing_records or [])
    completed = {
        (record.modulus, record.lam, record.composition, record.subset_seed, record.init_seed)
        for record in records
    }
    for group in dev_groups:
        full_dataset = build_full_dataset(group)
        train_size = int(len(full_dataset) * train_fraction)
        for spec in design_points:
            for lam in lambdas:
                for subset_seed in subset_seeds:
                    train_dataset = sample_full_rank_subset(
                        full_dataset,
                        size=train_size,
                        seed=subset_seed,
                        skew=spec.skew,
                        axis=spec.axis,
                    )
                    holdout_mask = np.ones(len(full_dataset), dtype=bool)
                    holdout_mask[train_dataset.indices] = False
                    test_dataset = full_dataset.subset(np.flatnonzero(holdout_mask))
                    proxy_capacity = capacity_shape(train_dataset)
                    proxy_excitation_output = excitation(train_dataset)
                    proxy_excitation_pair = pair_excitation(train_dataset)
                    for init_seed in init_seeds:
                        key = (group.order, lam, spec.name, subset_seed, init_seed)
                        if key in completed:
                            continue
                        config = TransformerConfig(**{**trainer_config.__dict__, "seed": init_seed, "weight_decay": lam})
                        _, history = train_model(
                            train_dataset,
                            test_dataset=test_dataset,
                            config=config,
                            early_stop_onset_threshold=onset_threshold,
                            early_stop_onset_window=onset_window,
                        )
                        memorization_index = _first_stable_threshold_index(
                            history.train_acc,
                            threshold=memorization_threshold,
                            window=memorization_window,
                        )
                        memorization_censored = memorization_index is None
                        if memorization_index is None:
                            memorization_index = len(history.eval_steps) - 1
                        onset = detect_onset(
                            history.eval_steps,
                            history.test_acc,
                            threshold=onset_threshold,
                            window=onset_window,
                        )
                        records.append(
                            CalibrationRecord(
                                modulus=group.order,
                                lam=lam,
                                composition=spec.name,
                                axis=spec.axis,
                                skew=spec.skew,
                                subset_seed=subset_seed,
                                init_seed=init_seed,
                                proxy_excitation_output=proxy_excitation_output,
                                proxy_excitation_pair=proxy_excitation_pair,
                                proxy_capacity=proxy_capacity,
                                measured_weight_norm=history.weight_norm[memorization_index],
                                memorization_step=history.eval_steps[memorization_index],
                                memorization_censored=memorization_censored,
                                onset_step=onset.max_step if onset.censored or onset.onset_step is None else onset.onset_step,
                                onset_censored=onset.censored,
                                train_acc=history.train_acc[-1],
                                test_acc=history.test_acc[-1],
                            )
                        )
                        completed.add(key)
                        if progress_callback is not None:
                            progress_callback(records)
    return records


def _first_stable_threshold_index(values: list[float], threshold: float, window: int) -> int | None:
    for start in range(0, len(values) - window + 1):
        if all(value >= threshold for value in values[start : start + window]):
            return start
    return None


def fit_calibration_bundle(
    records: list[CalibrationRecord],
    fit_score_scale: bool = True,
    excitation_mode: str = DEFAULT_EXCITATION_MODE,
) -> dict[str, Any]:
    """Fit the two global 1-D calibration curves (composition-blind by design).

    Curve 1: log-log shape map from the raw capacity proxy to the measured
    memorization weight norm. Curve 2: lambda-scaling offsets with log-lambda
    interpolation. Plus one global unit scale that puts capacity into
    excitation units. No composition-dependent term is fitted anywhere, so the
    frozen score cannot look up the composition it is asked to predict.
    """
    if not records:
        raise ValueError("No calibration records provided")
    fit_records = [record for record in records if not record.memorization_censored]
    if len(fit_records) < 3:
        raise ValueError("Capacity calibration requires at least three uncensored memorization records")
    log_proxy = np.log(np.maximum([r.proxy_capacity for r in fit_records], 1e-8))
    log_measured = np.log(np.maximum([r.measured_weight_norm for r in fit_records], 1e-8))
    reference_log_proxy = float(np.median(log_proxy))
    lambda_levels = sorted({f"{record.lam:.8g}" for record in fit_records}, key=float)
    design_columns = [np.ones(len(fit_records)), log_proxy - reference_log_proxy]
    design_columns.extend(
        np.asarray([1.0 if f"{record.lam:.8g}" == level else 0.0 for record in fit_records])
        for level in lambda_levels[1:]
    )
    design = np.stack(design_columns, axis=1)
    ridge = 1e-6 * np.eye(design.shape[1])
    ridge[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + ridge, design.T @ log_measured)
    intercept = float(coefficients[0])
    slope = float(coefficients[1])
    cursor = 2
    lambda_curve = {lambda_levels[0]: 0.0}
    for level in lambda_levels[1:]:
        lambda_curve[level] = float(coefficients[cursor])
        cursor += 1
    diagnostics = calibration_diagnostics(records)
    bundle = {
        "version": CALIBRATION_BUNDLE_VERSION,
        "record_schema_version": CALIBRATION_RECORD_SCHEMA_VERSION,
        "capacity_proxy_version": CAPACITY_PROXY_VERSION,
        "excitation_mode": excitation_mode,
        "shape_curve": {"intercept": float(intercept), "slope": float(slope)},
        "relative_reference": {"log_proxy": reference_log_proxy, "proxy_capacity": float(np.exp(reference_log_proxy))},
        "score_capacity_scale": 1.0,
        "lambda_curve": lambda_curve,
        "diagnostics": diagnostics,
    }
    if fit_score_scale:
        score_scale = fit_score_capacity_scale(records, bundle, excitation_mode=excitation_mode)
        bundle["score_capacity_scale"] = score_scale["scale"]
        bundle["diagnostics"]["score_unit_calibration"] = score_scale
    return bundle


def record_excitation(record: CalibrationRecord, excitation_mode: str = DEFAULT_EXCITATION_MODE) -> float:
    return combined_excitation(record.proxy_excitation_pair, record.proxy_excitation_output, mode=excitation_mode)


def fit_score_capacity_scale(
    records: list[CalibrationRecord],
    bundle: dict[str, Any],
    excitation_mode: str = DEFAULT_EXCITATION_MODE,
) -> dict[str, Any]:
    """Freeze the single excitation/capacity unit ratio on dev outcomes.

    This is the semi-empirical step the paper declares openly: the g = 0
    boundary is placed once on development events (balanced-accuracy sweep over
    the 1-D ratio) and then frozen for all test moduli. It is a single global
    scalar; it carries no composition information.
    """
    labels = np.asarray([0 if record.onset_censored else 1 for record in records], dtype=np.int64)
    if len(np.unique(labels)) < 2:
        raise ValueError("Score-unit calibration requires both grokking and censored development runs")
    ratios = []
    for record in records:
        relative_capacity = calibrated_capacity(
            record.proxy_capacity,
            lam=record.lam,
            calibration_bundle={**bundle, "score_capacity_scale": 1.0},
        )
        ratios.append(record.lam * record_excitation(record, excitation_mode) / max(relative_capacity, 1e-12))
    ratios_arr = np.asarray(ratios, dtype=np.float64)
    best = _best_score_threshold(ratios_arr, labels)
    cell_events = defaultdict(list)
    for record, label in zip(records, labels, strict=True):
        cell_events[(record.modulus, f"{record.lam:.8g}", record.composition, record.subset_seed)].append(int(label))
    per_dataset_cell = {
        f"{modulus}|{lam}|{composition}|subset_{subset_seed}": {
            "event_fraction": float(np.mean(values)),
            "run_count": len(values),
        }
        for (modulus, lam, composition, subset_seed), values in sorted(cell_events.items())
    }
    leave_one_modulus_out = []
    for modulus in sorted({record.modulus for record in records}):
        train_mask = np.asarray([record.modulus != modulus for record in records], dtype=bool)
        eval_mask = ~train_mask
        if len(np.unique(labels[train_mask])) < 2 or len(np.unique(labels[eval_mask])) < 2:
            continue
        fold = _best_score_threshold(ratios_arr[train_mask], labels[train_mask])
        predicted = ratios_arr[eval_mask] >= fold[2]
        positives = labels[eval_mask] == 1
        negatives = ~positives
        balanced_accuracy = 0.5 * (
            float(np.mean(predicted[positives]))
            + float(np.mean(~predicted[negatives]))
        )
        leave_one_modulus_out.append(
            {
                "held_out_modulus": modulus,
                "threshold": fold[2],
                "balanced_accuracy": balanced_accuracy,
            }
        )
    return {
        "scale": best[2],
        "balanced_accuracy": best[0],
        "event_count": int(labels.sum()),
        "censored_count": int((1 - labels).sum()),
        "ratio_min": float(ratios_arr.min()),
        "ratio_max": float(ratios_arr.max()),
        "per_dataset_cell": per_dataset_cell,
        "leave_one_modulus_out": leave_one_modulus_out,
    }


def _best_score_threshold(ratios: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    unique = np.unique(ratios)
    candidates = np.concatenate(
        [
            [max(float(unique[0]) * 0.5, 1e-12)],
            (unique[:-1] + unique[1:]) / 2.0,
            [float(unique[-1]) * 1.5],
        ]
    )
    positives = labels == 1
    negatives = ~positives
    best = None
    for threshold in candidates:
        predicted = ratios >= threshold
        true_positive_rate = float(np.mean(predicted[positives]))
        true_negative_rate = float(np.mean(~predicted[negatives]))
        balanced_accuracy = 0.5 * (true_positive_rate + true_negative_rate)
        candidate = (balanced_accuracy, -abs(float(threshold) - float(np.median(ratios))), float(threshold))
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best


def predict_weight_norm(record: CalibrationRecord, bundle: dict[str, Any]) -> float:
    shape = bundle["shape_curve"]
    reference = bundle["relative_reference"]
    log_prediction = shape["intercept"] + shape["slope"] * (
        np.log(max(record.proxy_capacity, 1e-8)) - reference["log_proxy"]
    )
    log_prediction += calibration_lambda_offset(record.lam, bundle["lambda_curve"])
    return float(np.exp(log_prediction))


def calibration_diagnostics(records: list[CalibrationRecord]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[CalibrationRecord]] = defaultdict(list)
    for record in records:
        grouped[(f"{record.lam:.8g}", record.composition)].append(record)
    grid = {}
    for (lam, composition), group_records in grouped.items():
        dataset_groups: dict[tuple[int, int], list[CalibrationRecord]] = defaultdict(list)
        for record in group_records:
            if not record.memorization_censored:
                dataset_groups[(record.modulus, record.subset_seed)].append(record)
        proxy = np.asarray([rows[0].proxy_capacity for rows in dataset_groups.values()], dtype=np.float64)
        measured = np.asarray(
            [np.mean([row.measured_weight_norm for row in rows]) for rows in dataset_groups.values()],
            dtype=np.float64,
        )
        corr = float(np.corrcoef(proxy, measured)[0, 1]) if len(proxy) > 1 else 1.0
        grid[f"{lam}|{composition}"] = {
            "dataset_count": len(dataset_groups),
            "run_count": len(group_records),
            "correlation": corr,
            "mean_proxy": float(proxy.mean()) if len(proxy) else 0.0,
            "mean_measured": float(measured.mean()) if len(measured) else 0.0,
            "memorization_censored_rate": float(
                np.mean([1.0 if record.memorization_censored else 0.0 for record in group_records])
            ),
        }
    return {"lambda_composition_grid": grid}


def transport_check(records: list[CalibrationRecord], fit_moduli: list[int], validate_moduli: list[int]) -> dict[str, Any]:
    fit_records = [r for r in records if r.modulus in fit_moduli]
    validate_records = [r for r in records if r.modulus in validate_moduli]
    bundle = fit_calibration_bundle(fit_records, fit_score_scale=False)
    errors = []
    for record in validate_records:
        if record.memorization_censored:
            continue
        predicted = predict_weight_norm(record, bundle)
        errors.append(abs(predicted - record.measured_weight_norm) / max(record.measured_weight_norm, 1e-8))
    return {
        "fit_moduli": fit_moduli,
        "validate_moduli": validate_moduli,
        "mean_relative_error": float(np.mean(errors)) if errors else 0.0,
        "max_relative_error": float(np.max(errors)) if errors else 0.0,
    }


def save_calibration_bundle(bundle: dict[str, Any], path: str | Path) -> None:
    write_json(path, bundle)


def load_partial_calibration_records(
    path: str | Path,
    expected_signature: dict[str, Any],
) -> list[CalibrationRecord]:
    candidate = Path(path)
    if not candidate.exists():
        return []
    payload = read_json(candidate)
    if payload.get("run_signature") != expected_signature:
        raise ValueError("Calibration checkpoint does not match the current run configuration")
    return [CalibrationRecord.from_dict(record) for record in payload.get("records", [])]
