from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
from scipy import stats


def spearman_rank(x: Iterable[float], y: Iterable[float]) -> float:
    x = np.asarray(list(x), dtype=np.float64)
    y = np.asarray(list(y), dtype=np.float64)
    if len(x) < 2 or len(y) < 2:
        return 0.0
    corr = stats.spearmanr(x, y, nan_policy="omit").statistic
    if np.isnan(corr):
        return 0.0
    return float(corr)


def bootstrap_ci(
    samples: np.ndarray,
    statistic_fn: Callable[[np.ndarray], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    samples = np.asarray(samples)
    point = float(statistic_fn(samples))
    if len(samples) == 0:
        return {"point": point, "lower": point, "upper": point}
    boot_values = []
    for _ in range(n_boot):
        indices = rng.integers(0, len(samples), size=len(samples))
        boot_values.append(float(statistic_fn(samples[indices])))
    lower = float(np.quantile(boot_values, alpha / 2))
    upper = float(np.quantile(boot_values, 1 - alpha / 2))
    return {"point": point, "lower": lower, "upper": upper}


def compare_bootstrap_correlations(
    x1: np.ndarray,
    x2: np.ndarray,
    target: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float | dict[str, float]]:
    rows = np.stack([x1, x2, target], axis=1)
    corr1 = lambda arr: spearman_rank(arr[:, 0], arr[:, 2])
    corr2 = lambda arr: spearman_rank(arr[:, 1], arr[:, 2])
    ci1 = bootstrap_ci(rows, corr1, n_boot=n_boot, seed=seed)
    ci2 = bootstrap_ci(rows, corr2, n_boot=n_boot, seed=seed + 1)
    return {
        "predictor_1": ci1,
        "predictor_2": ci2,
        "gap": float(ci1["point"] - ci2["point"]),
    }


def censored_rank_score(
    predictor: Iterable[float],
    durations: Iterable[int | float],
    events: Iterable[int | bool],
) -> dict[str, float | int]:
    predictor_arr = np.asarray(list(predictor), dtype=np.float64)
    durations_arr = np.asarray(list(durations), dtype=np.float64)
    events_arr = np.asarray(list(events), dtype=np.int64)
    if not (len(predictor_arr) == len(durations_arr) == len(events_arr)):
        raise ValueError("predictor, durations, and events must have identical lengths")
    concordant = 0.0
    comparable = 0
    for left in range(len(predictor_arr)):
        for right in range(left + 1, len(predictor_arr)):
            if durations_arr[left] < durations_arr[right] and events_arr[left] == 1:
                earlier, later = left, right
            elif durations_arr[right] < durations_arr[left] and events_arr[right] == 1:
                earlier, later = right, left
            else:
                continue
            comparable += 1
            if predictor_arr[earlier] < predictor_arr[later]:
                concordant += 1.0
            elif predictor_arr[earlier] == predictor_arr[later]:
                concordant += 0.5
    if comparable == 0:
        return {"score": 0.0, "concordance": 0.5, "comparable_pairs": 0}
    concordance = concordant / comparable
    return {
        "score": float(2.0 * concordance - 1.0),
        "concordance": float(concordance),
        "comparable_pairs": comparable,
    }


def compare_bootstrap_censored_ranks(
    x1: np.ndarray,
    x2: np.ndarray,
    durations: np.ndarray,
    events: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float | dict[str, float]]:
    rows = np.stack([x1, x2, durations, events], axis=1)
    rng = np.random.default_rng(seed)
    first = censored_rank_score(x1, durations, events)
    second = censored_rank_score(x2, durations, events)
    first_boot = []
    second_boot = []
    for _ in range(n_boot):
        indices = rng.integers(0, len(rows), size=len(rows))
        sample = rows[indices]
        first_boot.append(censored_rank_score(sample[:, 0], sample[:, 2], sample[:, 3])["score"])
        second_boot.append(censored_rank_score(sample[:, 1], sample[:, 2], sample[:, 3])["score"])

    def interval(values: list[float], point: float) -> dict[str, float]:
        return {
            "point": float(point),
            "lower": float(np.quantile(values, 0.025)),
            "upper": float(np.quantile(values, 0.975)),
        }

    return {
        "predictor_1": interval(first_boot, float(first["score"])),
        "predictor_2": interval(second_boot, float(second["score"])),
        "gap": float(first["score"] - second["score"]),
    }


def ordinal_agreement(predicted: Iterable[float], observed: Iterable[float]) -> float:
    predicted = np.asarray(list(predicted), dtype=np.float64)
    observed = np.asarray(list(observed), dtype=np.float64)
    if len(predicted) < 2:
        return 1.0
    agree = 0
    total = 0
    for i in range(len(predicted)):
        for j in range(i + 1, len(predicted)):
            dp = np.sign(predicted[i] - predicted[j])
            do = np.sign(observed[i] - observed[j])
            if dp == do:
                agree += 1
            total += 1
    return float(agree / max(total, 1))


def _censored_pair_order(
    left_value: float,
    left_censored: bool,
    right_value: float,
    right_censored: bool,
) -> int | None:
    """Ordering of a right-censored pair: -1 (left smaller), 0 (tie), +1, or None.

    Right-censoring means the true value exceeds the recorded bound. Two
    censored items are never orderable. A censored item is known to exceed an
    uncensored one only when its bound is at least the uncensored value.
    """
    if left_censored and right_censored:
        return None
    if left_censored:
        if left_value >= right_value:
            return 1
        return None
    if right_censored:
        if right_value >= left_value:
            return -1
        return None
    return int(np.sign(left_value - right_value))


def censored_ordinal_agreement(
    predicted: Iterable[float],
    predicted_censored: Iterable[bool],
    observed: Iterable[float],
    observed_censored: Iterable[bool],
) -> dict[str, float | int]:
    """Pairwise ordinal agreement under right-censoring, without boundary sentinels.

    Only pairs whose order is determined on BOTH sides enter the score, so
    saturation at the grid boundary can never inflate agreement. Excluded pair
    counts are reported explicitly instead of being dropped silently.
    """
    predicted_arr = [float(v) for v in predicted]
    predicted_cens = [bool(v) for v in predicted_censored]
    observed_arr = [float(v) for v in observed]
    observed_cens = [bool(v) for v in observed_censored]
    if not (len(predicted_arr) == len(predicted_cens) == len(observed_arr) == len(observed_cens)):
        raise ValueError("predicted/observed values and censoring flags must have identical lengths")
    total_pairs = 0
    used_pairs = 0
    agree = 0
    excluded_observed = 0
    excluded_predicted = 0
    for i in range(len(predicted_arr)):
        for j in range(i + 1, len(predicted_arr)):
            total_pairs += 1
            observed_order = _censored_pair_order(
                observed_arr[i], observed_cens[i], observed_arr[j], observed_cens[j]
            )
            if observed_order is None:
                excluded_observed += 1
                continue
            predicted_order = _censored_pair_order(
                predicted_arr[i], predicted_cens[i], predicted_arr[j], predicted_cens[j]
            )
            if predicted_order is None:
                excluded_predicted += 1
                continue
            used_pairs += 1
            if predicted_order == observed_order:
                agree += 1
    agreement = float(agree / used_pairs) if used_pairs else float("nan")
    return {
        "ordinal_agreement": agreement,
        "total_pairs": total_pairs,
        "comparable_pairs": used_pairs,
        "agreeing_pairs": agree,
        "excluded_pairs_observed_censoring": excluded_observed,
        "excluded_pairs_predicted_censoring": excluded_predicted,
    }


def kaplan_meier(durations: Iterable[int], events: Iterable[int]) -> dict[str, list[float]]:
    durations = np.asarray(list(durations), dtype=np.int64)
    events = np.asarray(list(events), dtype=np.int64)
    unique_times = np.unique(durations)
    at_risk = len(durations)
    survival = 1.0
    survival_curve = []
    for time in unique_times:
        event_count = int(np.sum((durations == time) & (events == 1)))
        censored_count = int(np.sum((durations == time) & (events == 0)))
        if at_risk > 0:
            survival *= 1.0 - (event_count / at_risk)
        survival_curve.append(float(survival))
        at_risk -= event_count + censored_count
    return {"times": unique_times.tolist(), "survival": survival_curve}


def restricted_mean_survival_time(
    durations: Iterable[int],
    events: Iterable[int],
    tau: int | float,
) -> float:
    durations_arr = np.asarray(list(durations), dtype=np.float64)
    events_arr = np.asarray(list(events), dtype=np.int64)
    if len(durations_arr) != len(events_arr):
        raise ValueError("durations and events must have identical lengths")
    if len(durations_arr) == 0:
        return 0.0
    at_risk = len(durations_arr)
    survival = 1.0
    previous_time = 0.0
    area = 0.0
    for time in sorted(set(float(value) for value in durations_arr if value <= tau)):
        area += survival * (time - previous_time)
        event_count = int(np.sum((durations_arr == time) & (events_arr == 1)))
        censored_count = int(np.sum((durations_arr == time) & (events_arr == 0)))
        if at_risk > 0:
            survival *= 1.0 - event_count / at_risk
        at_risk -= event_count + censored_count
        previous_time = time
    if previous_time < tau:
        area += survival * (float(tau) - previous_time)
    return float(area)


def kaplan_meier_median(durations: Iterable[int], events: Iterable[int]) -> float | None:
    curve = kaplan_meier(durations, events)
    for time, survival in zip(curve["times"], curve["survival"], strict=True):
        if survival <= 0.5:
            return float(time)
    return None
