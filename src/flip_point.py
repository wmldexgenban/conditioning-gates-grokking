from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.common import GroupDataset
from src.group_tasks import composition_display_name, sample_composition_subset
from src.onset import detect_onset
from src.score import g_score
from src.stats_utils import censored_ordinal_agreement
from src.train_grok import TransformerConfig, train_model


@dataclass
class FlipPointSummary:
    composition: str
    observed_lambda_star: float
    observed_censored: bool
    predicted_lambda_star: float
    predicted_censored: bool
    critical_fraction_by_lambda: dict[str, float]
    per_subset_critical_fraction: dict[str, dict[str, float]]
    per_subset_observed_lambda_star: dict[str, dict[str, float | bool]]
    per_subset_predicted_lambda_star: dict[str, dict[str, float | bool]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "composition": self.composition,
            "observed_lambda_star": self.observed_lambda_star,
            "observed_censored": self.observed_censored,
            "predicted_lambda_star": self.predicted_lambda_star,
            "predicted_censored": self.predicted_censored,
            "critical_fraction_by_lambda": self.critical_fraction_by_lambda,
            "per_subset_critical_fraction": self.per_subset_critical_fraction,
            "per_subset_observed_lambda_star": self.per_subset_observed_lambda_star,
            "per_subset_predicted_lambda_star": self.per_subset_predicted_lambda_star,
        }


def scan_lambda_grid(
    full_dataset: GroupDataset,
    train_size: int,
    lambdas: list[float],
    subset_seeds: list[int],
    init_seeds: list[int],
    trainer_config: TransformerConfig,
    composition: Any,
    onset_threshold: float = 0.95,
    onset_window: int = 3,
    calibration_bundle: dict | None = None,
) -> FlipPointSummary:
    critical_fraction = {}
    train_subsets = {
        subset_seed: sample_composition_subset(full_dataset, size=train_size, seed=subset_seed, composition=composition)
        for subset_seed in subset_seeds
    }
    per_subset_scores = {subset_seed: [] for subset_seed in subset_seeds}
    per_subset_critical_fraction: dict[str, dict[str, float]] = {str(subset_seed): {} for subset_seed in subset_seeds}
    for lam in lambdas:
        all_events = []
        for subset_seed in subset_seeds:
            train_dataset = train_subsets[subset_seed]
            test_mask = np.ones(len(full_dataset), dtype=bool)
            test_mask[train_dataset.indices] = False
            test_dataset = full_dataset.subset(np.flatnonzero(test_mask))
            subset_events = []
            for init_seed in init_seeds:
                config = TransformerConfig(**{**trainer_config.__dict__, "seed": init_seed, "weight_decay": lam})
                _, history = train_model(
                    train_dataset,
                    test_dataset=test_dataset,
                    config=config,
                    early_stop_onset_threshold=onset_threshold,
                    early_stop_onset_window=onset_window,
                )
                onset = detect_onset(history.eval_steps, history.test_acc, threshold=onset_threshold, window=onset_window)
                event = 0 if onset.censored else 1
                subset_events.append(event)
                all_events.append(event)
            lam_key = f"{lam:.8g}"
            per_subset_critical_fraction[str(subset_seed)][lam_key] = float(np.mean(subset_events))
            per_subset_scores[subset_seed].append(
                (lam, g_score(train_dataset, p=full_dataset.group.order, lam=lam, calibration_bundle=calibration_bundle)["g"])
            )
        critical_fraction[f"{lam:.8g}"] = float(np.mean(all_events))
    per_subset_observed = {}
    for subset_seed in subset_seeds:
        value, censored = _observed_flip_lambda(per_subset_critical_fraction[str(subset_seed)], lambdas)
        per_subset_observed[str(subset_seed)] = {"lambda_star": value, "censored": censored}
    per_subset_predicted = {}
    for subset_seed in subset_seeds:
        value, censored = _predicted_flip_lambda(per_subset_scores[subset_seed], lambdas)
        per_subset_predicted[str(subset_seed)] = {"lambda_star": value, "censored": censored}
    observed_value, observed_censored = _aggregate_flip(per_subset_observed)
    predicted_value, predicted_censored = _aggregate_flip(per_subset_predicted)
    return FlipPointSummary(
        composition=composition_display_name(composition),
        observed_lambda_star=observed_value,
        observed_censored=observed_censored,
        predicted_lambda_star=predicted_value,
        predicted_censored=predicted_censored,
        critical_fraction_by_lambda=critical_fraction,
        per_subset_critical_fraction=per_subset_critical_fraction,
        per_subset_observed_lambda_star=per_subset_observed,
        per_subset_predicted_lambda_star=per_subset_predicted,
    )


def compare_flip_order(summaries: list[FlipPointSummary]) -> dict[str, Any]:
    observed = [summary.observed_lambda_star for summary in summaries]
    observed_censored = [summary.observed_censored for summary in summaries]
    predicted = [summary.predicted_lambda_star for summary in summaries]
    predicted_censored = [summary.predicted_censored for summary in summaries]
    agreement = censored_ordinal_agreement(
        predicted,
        predicted_censored,
        observed,
        observed_censored,
    )
    return {
        **agreement,
        "observed": observed,
        "observed_censored": observed_censored,
        "predicted": predicted,
        "predicted_censored": predicted_censored,
    }


def _observed_flip_lambda(critical_fraction: dict[str, float], lambdas: list[float]) -> tuple[float, bool]:
    """First grid lambda with majority grokking, or right-censored at the grid max.

    A censored result means the flip was NOT observed anywhere on the grid
    (lambda* > max(lambdas)); it must never be treated as an observation at the
    boundary value.
    """
    for lam in lambdas:
        if critical_fraction[f"{lam:.8g}"] >= 0.5:
            return float(lam), False
    return float(lambdas[-1]), True


def _predicted_flip_lambda(score_track: list[tuple[float, float]], lambdas: list[float]) -> tuple[float, bool]:
    for lam, score_value in score_track:
        if score_value >= 0.0:
            return float(lam), False
    return float(lambdas[-1]), True


def _aggregate_flip(per_subset: dict[str, dict[str, float | bool]]) -> tuple[float, bool]:
    values = [float(row["lambda_star"]) for row in per_subset.values()]
    censored_flags = [bool(row["censored"]) for row in per_subset.values()]
    if not values:
        raise ValueError("No subset flip results to aggregate")
    censored = sum(censored_flags) * 2 > len(censored_flags)
    uncensored_values = [value for value, flag in zip(values, censored_flags, strict=True) if not flag]
    if censored or not uncensored_values:
        return float(np.max(values)), True if censored else False
    return float(np.median(uncensored_values)), False
