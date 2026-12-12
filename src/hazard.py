from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import expit


@dataclass
class HazardFit:
    time_bins: list[int]
    baseline_coefficients: list[float]
    baseline_knots: list[float]
    beta_g: float
    g_center: float
    g_scale: float
    log_likelihood: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_bins": self.time_bins,
            "intercepts": _baseline_logits(self).tolist(),
            "baseline_coefficients": self.baseline_coefficients,
            "baseline_knots": self.baseline_knots,
            "beta_g": self.beta_g,
            "g_center": self.g_center,
            "g_scale": self.g_scale,
            "log_likelihood": self.log_likelihood,
        }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return expit(x)


def _baseline_design(time_bins: list[int], knots: list[float]) -> np.ndarray:
    scaled_time = np.asarray(time_bins, dtype=np.float64) / max(float(time_bins[-1]), 1.0)
    columns = [
        np.ones_like(scaled_time),
        scaled_time,
        scaled_time**2,
    ]
    columns.extend(np.maximum(scaled_time - knot, 0.0) for knot in knots)
    return np.stack(columns, axis=1)


def _baseline_logits(fit: HazardFit) -> np.ndarray:
    design = _baseline_design(fit.time_bins, fit.baseline_knots)
    return design @ np.asarray(fit.baseline_coefficients, dtype=np.float64)


def _expand_person_period(
    durations: np.ndarray,
    events: np.ndarray,
    standardized_g: np.ndarray,
    time_bins: list[int],
    baseline_knots: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    labels = []
    row_times = []
    baseline = _baseline_design(time_bins, baseline_knots)
    for duration, event, g_value in zip(durations, events, standardized_g, strict=True):
        for bin_index, time in enumerate(time_bins):
            if time > duration:
                break
            row = np.concatenate([baseline[bin_index], [g_value]])
            rows.append(row)
            labels.append(1.0 if (event == 1 and time == duration) else 0.0)
            row_times.append(float(time) / max(float(time_bins[-1]), 1.0))
    return (
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels, dtype=np.float64),
        np.asarray(row_times, dtype=np.float64),
    )


def _validate_time_grid(durations: np.ndarray, events: np.ndarray, time_bins: list[int]) -> None:
    if not time_bins or any(time <= 0 for time in time_bins):
        raise ValueError("Hazard time grid must contain positive times")
    if time_bins != sorted(set(time_bins)):
        raise ValueError("Hazard time grid must be strictly increasing and unique")
    if time_bins[-1] < int(durations.max()):
        raise ValueError("Hazard time grid must cover every observed duration")
    event_times = set(int(value) for value in durations[events == 1])
    missing = sorted(event_times.difference(time_bins))
    if missing:
        raise ValueError(f"Observed event times are absent from the hazard grid: {missing}")


def _fit_logistic_irls(
    design: np.ndarray,
    labels: np.ndarray,
    ridge: float,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, float, np.ndarray]:
    coef = np.zeros(design.shape[1], dtype=np.float64)
    penalty = ridge * np.eye(design.shape[1], dtype=np.float64)
    penalty[0, 0] = 0.0
    hessian = np.eye(design.shape[1], dtype=np.float64)
    for _ in range(max_iter):
        logits = design @ coef
        probs = np.clip(_sigmoid(logits), 1e-6, 1 - 1e-6)
        weights = probs * (1.0 - probs)
        z = logits + (labels - probs) / weights
        weighted_design = design * weights[:, None]
        hessian = design.T @ weighted_design + penalty
        rhs = design.T @ (weights * z)
        new_coef = np.linalg.solve(hessian, rhs)
        if np.max(np.abs(new_coef - coef)) < tol:
            coef = new_coef
            break
        coef = new_coef
    logits = design @ coef
    probs = np.clip(_sigmoid(logits), 1e-6, 1 - 1e-6)
    log_likelihood = float(np.sum(labels * np.log(probs) + (1 - labels) * np.log(1 - probs)))
    return coef, log_likelihood, hessian


def fit_discrete_time_hazard(
    durations: np.ndarray,
    events: np.ndarray,
    g_values: np.ndarray,
    ridge: float = 1e-4,
    max_iter: int = 100,
    tol: float = 1e-6,
    time_bins: list[int] | None = None,
    baseline_knots: tuple[float, ...] = (0.25, 0.5, 0.75),
) -> HazardFit:
    durations = np.asarray(durations, dtype=np.int64)
    events = np.asarray(events, dtype=np.int64)
    g_values = np.asarray(g_values, dtype=np.float64)
    if time_bins is None:
        step = int(np.gcd.reduce(durations[durations > 0]))
        time_bins = list(range(step, int(durations.max()) + 1, step))
    _validate_time_grid(durations, events, time_bins)
    g_center = float(np.mean(g_values))
    g_scale = max(float(np.std(g_values)), 1e-8)
    standardized_g = (g_values - g_center) / g_scale
    knots = list(baseline_knots)
    design, labels, _ = _expand_person_period(durations, events, standardized_g, time_bins, knots)
    coef, log_likelihood, _ = _fit_logistic_irls(design, labels, ridge, max_iter, tol)
    return HazardFit(
        time_bins=time_bins,
        baseline_coefficients=coef[:-1].tolist(),
        baseline_knots=knots,
        beta_g=float(coef[-1]),
        g_center=g_center,
        g_scale=g_scale,
        log_likelihood=log_likelihood,
    )


def predict_survival_curves(fit: HazardFit, g_values: np.ndarray) -> np.ndarray:
    g_values = np.asarray(g_values, dtype=np.float64)
    standardized_g = (g_values - fit.g_center) / max(fit.g_scale, 1e-8)
    intercepts = _baseline_logits(fit)
    hazards = _sigmoid(intercepts[None, :] + standardized_g[:, None] * fit.beta_g)
    survival = np.cumprod(1.0 - hazards, axis=1)
    return survival


def predict_event_time_pmf(fit: HazardFit, g_values: np.ndarray) -> np.ndarray:
    survival = predict_survival_curves(fit, g_values)
    survival_before = np.concatenate([np.ones((len(survival), 1)), survival[:, :-1]], axis=1)
    return np.maximum(survival_before - survival, 0.0)


def median_onset_prediction(fit: HazardFit, g_values: np.ndarray) -> np.ndarray:
    survival = predict_survival_curves(fit, g_values)
    medians = np.full(len(g_values), fit.time_bins[-1], dtype=np.float64)
    for idx, curve in enumerate(survival):
        below = np.flatnonzero(curve <= 0.5)
        if len(below):
            medians[idx] = fit.time_bins[int(below[0])]
    return medians


def conditional_median_onset_prediction(fit: HazardFit, g_values: np.ndarray) -> np.ndarray:
    pmf = predict_event_time_pmf(fit, g_values)
    medians = np.full(len(g_values), fit.time_bins[-1], dtype=np.float64)
    for idx, event_mass in enumerate(pmf):
        total = float(event_mass.sum())
        if total <= 1e-12:
            continue
        cumulative = np.cumsum(event_mass) / total
        medians[idx] = fit.time_bins[int(np.flatnonzero(cumulative >= 0.5)[0])]
    return medians


def time_varying_effect_test(
    fit: HazardFit,
    durations: np.ndarray,
    events: np.ndarray,
    g_values: np.ndarray,
    ridge: float = 1e-4,
) -> dict[str, float]:
    durations = np.asarray(durations, dtype=np.int64)
    events = np.asarray(events, dtype=np.int64)
    g_values = np.asarray(g_values, dtype=np.float64)
    _validate_time_grid(durations, events, fit.time_bins)
    standardized = (g_values - fit.g_center) / max(fit.g_scale, 1e-8)
    design, labels, row_times = _expand_person_period(
        durations,
        events,
        standardized,
        fit.time_bins,
        fit.baseline_knots,
    )
    interaction = design[:, -1] * row_times
    expanded = np.column_stack([design, interaction])
    coefficients, log_likelihood, hessian = _fit_logistic_irls(
        expanded,
        labels,
        ridge=ridge,
        max_iter=100,
        tol=1e-6,
    )
    covariance = np.linalg.pinv(hessian)
    standard_error = float(np.sqrt(max(covariance[-1, -1], 1e-12)))
    z_value = float(coefficients[-1] / standard_error)
    p_value = float(2.0 * stats.norm.sf(abs(z_value)))
    return {
        "interaction_coefficient": float(coefficients[-1]),
        "standard_error": standard_error,
        "z_value": z_value,
        "p_value": p_value,
        "expanded_log_likelihood": log_likelihood,
    }


def schoenfeld_like_test(
    fit: HazardFit,
    durations: np.ndarray,
    events: np.ndarray,
    g_values: np.ndarray,
) -> dict[str, float]:
    return time_varying_effect_test(fit, durations, events, g_values)


def onset_quantile_calibration(
    fit: HazardFit,
    durations: np.ndarray,
    events: np.ndarray,
    g_values: np.ndarray,
    quantiles: tuple[float, ...] = (0.25, 0.5, 0.75),
) -> dict[str, Any]:
    pmf = predict_event_time_pmf(fit, g_values)
    return onset_quantile_calibration_from_pmfs(fit.time_bins, pmf, durations, events, quantiles=quantiles)


def onset_quantile_calibration_from_pmfs(
    time_bins: list[int],
    event_time_pmfs: np.ndarray,
    durations: np.ndarray,
    events: np.ndarray,
    quantiles: tuple[float, ...] = (0.25, 0.5, 0.75),
) -> dict[str, Any]:
    aggregate_mass = np.asarray(event_time_pmfs, dtype=np.float64).sum(axis=0)
    total_mass = float(aggregate_mass.sum())
    predicted_cdf = np.cumsum(aggregate_mass) / max(total_mass, 1e-12)
    observed_events = durations[events == 1]
    calibration = {}
    for q in quantiles:
        predicted_indices = np.flatnonzero(predicted_cdf >= q)
        predicted = time_bins[int(predicted_indices[0])] if len(predicted_indices) else time_bins[-1]
        calibration[f"q{q:.2f}"] = {
            "predicted": float(predicted),
            "observed": float(np.quantile(observed_events, q)) if len(observed_events) else float(np.max(durations)),
        }
    return calibration


def simulate_hazard_dataset(
    num_subjects: int,
    time_bins: list[int],
    baseline_logits: list[float],
    beta_g: float,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    g_values = rng.normal(size=num_subjects)
    durations = []
    events = []
    for g_value in g_values:
        event_time = time_bins[-1]
        event = 0
        for time, base_logit in zip(time_bins, baseline_logits, strict=True):
            hazard = float(_sigmoid(np.asarray(base_logit + beta_g * g_value)))
            if rng.uniform() < hazard:
                event_time = time
                event = 1
                break
        durations.append(event_time)
        events.append(event)
    return np.asarray(durations, dtype=np.int64), np.asarray(events, dtype=np.int64), g_values


def simulation_based_calibration(
    num_trials: int,
    num_subjects: int,
    time_bins: list[int],
    baseline_logits: list[float],
    beta_g: float,
    seed: int = 0,
) -> dict[str, Any]:
    recovered = []
    for trial in range(num_trials):
        durations, events, g_values = simulate_hazard_dataset(
            num_subjects=num_subjects,
            time_bins=time_bins,
            baseline_logits=baseline_logits,
            beta_g=beta_g,
            seed=seed + trial,
        )
        fit = fit_discrete_time_hazard(durations, events, g_values)
        recovered.append(fit.beta_g)
    recovered = np.asarray(recovered, dtype=np.float64)
    return {
        "target_beta": float(beta_g),
        "mean_recovered_beta": float(np.mean(recovered)),
        "std_recovered_beta": float(np.std(recovered)),
        "bias": float(np.mean(recovered) - beta_g),
    }
