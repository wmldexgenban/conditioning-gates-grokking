from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from src.stats_utils import (
    censored_rank_score,
    compare_bootstrap_censored_ranks,
    compare_bootstrap_correlations,
    spearman_rank,
)


@dataclass
class AttributionSummary:
    rank_g: float
    rank_power: float
    gap: float
    rank_metric: str
    comparable_pairs: int
    bootstrap: dict[str, Any]
    coefficients: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_g": self.rank_g,
            "rank_power": self.rank_power,
            "gap": self.gap,
            "rank_metric": self.rank_metric,
            "comparable_pairs": self.comparable_pairs,
            "bootstrap": self.bootstrap,
            "coefficients": self.coefficients,
        }


def logo_arrays(logo_payload: dict[str, Any]) -> dict[str, np.ndarray]:
    records = logo_payload["records"]
    has_group_rmst = all("criticality_rmst" in record for record in records)
    durations = np.asarray(
        [
            record["criticality_rmst"]
            if has_group_rmst
            else record.get("duration", record.get("delta_onset", 0.0))
            for record in records
        ],
        dtype=np.float64,
    )
    events = np.ones(len(records), dtype=np.int64) if has_group_rmst else np.asarray(
        [record.get("event", 0 if record.get("censored", False) else 1) for record in records],
        dtype=np.int64,
    )
    return {
        "duration": durations,
        "event": events,
        "delta_duration": np.asarray(
            [record.get("delta_duration", record.get("delta_onset", 0.0)) for record in records],
            dtype=np.float64,
        ),
        "delta_g": np.asarray([record["delta_g"] for record in records], dtype=np.float64),
        "delta_power": np.asarray([record["delta_power"] for record in records], dtype=np.float64),
        "group_size": np.asarray([record["group_size"] for record in records], dtype=np.float64),
        "label_balance": np.asarray([record["stats"]["label_balance_l2"] for record in records], dtype=np.float64),
        "geometry_spread": np.asarray([record["stats"]["geometry_spread"] for record in records], dtype=np.float64),
    }


def fit_group_survival_datamodel(logo_payload: dict[str, Any]) -> AttributionSummary:
    arrays = logo_arrays(logo_payload)
    features = np.stack(
        [
            arrays["delta_g"],
            arrays["delta_power"],
            arrays["group_size"],
            arrays["label_balance"],
            arrays["geometry_spread"],
        ],
        axis=1,
    )
    coefficients = _fit_cox_ridge(features, arrays["duration"], arrays["event"])
    if np.all(arrays["event"] == 1):
        rank_metric = "spearman"
        rank_g = spearman_rank(arrays["delta_g"], arrays["delta_duration"])
        rank_power = spearman_rank(arrays["delta_power"], arrays["delta_duration"])
        bootstrap = compare_bootstrap_correlations(
            arrays["delta_g"],
            arrays["delta_power"],
            arrays["delta_duration"],
        )
        comparable_pairs = int(len(arrays["event"]) * (len(arrays["event"]) - 1) // 2)
    else:
        rank_metric = "censor_adjusted_somers_d"
        g_rank = censored_rank_score(arrays["delta_g"], arrays["duration"], arrays["event"])
        power_rank = censored_rank_score(arrays["delta_power"], arrays["duration"], arrays["event"])
        rank_g = float(g_rank["score"])
        rank_power = float(power_rank["score"])
        comparable_pairs = int(g_rank["comparable_pairs"])
        bootstrap = compare_bootstrap_censored_ranks(
            arrays["delta_g"],
            arrays["delta_power"],
            arrays["duration"],
            arrays["event"],
        )
    return AttributionSummary(
        rank_g=rank_g,
        rank_power=rank_power,
        gap=rank_g - rank_power,
        rank_metric=rank_metric,
        comparable_pairs=comparable_pairs,
        bootstrap=bootstrap,
        coefficients={
            "delta_g": float(coefficients[0]),
            "delta_power": float(coefficients[1]),
            "group_size": float(coefficients[2]),
            "label_balance": float(coefficients[3]),
            "geometry_spread": float(coefficients[4]),
        },
    )


def _fit_cox_ridge(
    features: np.ndarray,
    durations: np.ndarray,
    events: np.ndarray,
    ridge: float = 1e-3,
) -> np.ndarray:
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-8)
    standardized = (features - center) / scale

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        risk_scores = standardized @ beta
        loss = 0.5 * ridge * float(beta @ beta)
        gradient = ridge * beta
        for index in np.flatnonzero(events == 1):
            risk_set = durations >= durations[index]
            scores = risk_scores[risk_set]
            maximum = float(np.max(scores))
            weights = np.exp(scores - maximum)
            denominator = float(weights.sum())
            loss -= risk_scores[index] - (maximum + np.log(denominator))
            gradient -= standardized[index] - np.sum(
                standardized[risk_set] * weights[:, None],
                axis=0,
            ) / denominator
        return float(loss), gradient

    result = minimize(
        lambda beta: objective(beta)[0],
        np.zeros(features.shape[1], dtype=np.float64),
        jac=lambda beta: objective(beta)[1],
        method="L-BFGS-B",
    )
    if not result.success:
        raise RuntimeError(f"Cox ridge fit failed: {result.message}")
    return np.asarray(result.x, dtype=np.float64) / scale
