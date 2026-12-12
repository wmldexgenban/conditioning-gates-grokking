from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np

from src.common import GroupDataset, read_json
from src.identifiability import canonical_frequencies, empirical_fourier_power, generalizing_design_matrix


MIN_CALIBRATION_BUNDLE_VERSION = 4


def output_effective_support_ratio(dataset: GroupDataset) -> float:
    counts = np.bincount(dataset.target, minlength=dataset.group.order).astype(np.float64)
    probs = counts / max(counts.sum(), 1.0)
    positive = probs > 0.0
    entropy = -np.sum(probs[positive] * np.log(probs[positive]))
    return float(np.exp(entropy) / max(dataset.group.order, 1))


def spectral_excitation(dataset: GroupDataset, key_frequencies: Iterable[int] | None = None, ridge: float = 1e-8) -> float:
    frequencies = list(key_frequencies) if key_frequencies is not None else canonical_frequencies(dataset.group.order, include_zero=False)
    matrix = generalizing_design_matrix(dataset, frequencies=frequencies, normalize=True)
    gram = (matrix.conj().T @ matrix) / max(len(dataset), 1)
    eigvals = np.linalg.eigvalsh(gram)
    return float(np.min(np.real(eigvals)) + ridge)


def excitation(dataset: GroupDataset, key_frequencies: Iterable[int] | None = None, ridge: float = 1e-8) -> float:
    return float(spectral_excitation(dataset, key_frequencies=key_frequencies, ridge=ridge) * output_effective_support_ratio(dataset))


def _token_contrast_basis(order: int) -> np.ndarray:
    centering = np.eye(order) - np.ones((order, order)) / order
    eigenvalues, eigenvectors = np.linalg.eigh(centering)
    return eigenvectors[:, eigenvalues > 1e-8]


def pair_excitation(dataset: GroupDataset, ridge: float = 0.0) -> float:
    """Minimum eigenvalue of the concatenated lhs/rhs token-contrast design.

    Unlike the output-character design (whose columns depend only on a*b), this
    design sees the lhs marginal, the rhs marginal, and the joint (a, b)
    dependence through the cross-block Gram terms. For abelian groups it is
    unitarily equivalent to concatenated per-token Fourier features. A value of
    zero means some token direction is completely unconstrained by the subset.
    """
    order = dataset.group.order
    basis = _token_contrast_basis(order)
    one_hot = np.eye(order, dtype=np.float64)
    design = np.concatenate([one_hot[dataset.lhs] @ basis, one_hot[dataset.rhs] @ basis], axis=1)
    scaled = design * np.sqrt(order)
    gram = (scaled.T @ scaled) / max(len(dataset), 1)
    eigvals = np.linalg.eigvalsh(gram)
    return float(max(np.min(np.real(eigvals)), 0.0) + ridge)


EXCITATION_MODES = ("product", "pair_only", "output_only", "min")

# Frozen 2026-07-15 by the Gate B causal probe: cyclic-addition grokking tracks
# output-Fourier conditioning and is invariant to token-marginal skew, so the
# outcome-selected excitation form is output-driven. `pair`/`product` are kept
# as pre-registered alternative hypotheses that Gate B falsifies. A calibration
# bundle's "excitation_mode" overrides this default; callers may pass explicitly.
DEFAULT_EXCITATION_MODE = "output_only"


def combined_excitation(pair_value: float, output_value: float, mode: str = "product") -> float:
    if mode == "product":
        return float(pair_value * output_value)
    if mode == "pair_only":
        return float(pair_value)
    if mode == "output_only":
        return float(output_value)
    if mode == "min":
        return float(min(pair_value, output_value))
    raise ValueError(f"Unknown excitation mode {mode!r}; expected one of {EXCITATION_MODES}")


def capacity_shape(
    dataset: GroupDataset,
    ridge: float = 1e-6,
) -> float:
    kernel = token_sharing_kernel(dataset)
    targets = np.eye(dataset.group.order, dtype=np.float64)[dataset.target]
    coefficients = np.linalg.solve(kernel + ridge * np.eye(len(dataset)), targets)
    return float(np.real(np.sum(targets * coefficients)) / max(len(dataset), 1))


def token_sharing_kernel(dataset: GroupDataset) -> np.ndarray:
    lhs_shared = dataset.lhs[:, None] == dataset.lhs[None, :]
    rhs_shared = dataset.rhs[:, None] == dataset.rhs[None, :]
    pair_shared = lhs_shared & rhs_shared
    # Equal-weight bias, lhs-token, rhs-token, and pair-specific feature blocks.
    return (
        1.0
        + lhs_shared.astype(np.float64)
        + rhs_shared.astype(np.float64)
        + pair_shared.astype(np.float64)
    ) / 4.0


def fourier_power_baseline(dataset: GroupDataset, key_frequencies: Iterable[int] | None = None) -> float:
    power = empirical_fourier_power(dataset, frequencies=key_frequencies)
    return float(sum(power.values()))


def lambda_star_from_terms(excitation_value: float, capacity_value: float, eps: float = 1e-8) -> float:
    return float(capacity_value / max(excitation_value, eps))


def decompose_delta_g(
    base_score: dict[str, float | str],
    reduced_score: dict[str, float | str],
    lam: float,
) -> dict[str, float]:
    """Exact Shapley decomposition of delta_g = g(base) - g(reduced).

    Splits the excitation part into conditioning (spectral), coverage, and
    pair contributions according to the excitation mode, plus the capacity
    contribution. The four components sum to delta_g exactly.
    """
    mode = str(base_score.get("excitation_mode", "product"))
    if mode != str(reduced_score.get("excitation_mode", "product")):
        raise ValueError("Cannot decompose scores computed under different excitation modes")
    a0, a1 = float(base_score["excitation_spectral"]), float(reduced_score["excitation_spectral"])
    b0, b1 = float(base_score["coverage_ratio"]), float(reduced_score["coverage_ratio"])
    c0, c1 = float(base_score["excitation_pair"]), float(reduced_score["excitation_pair"])
    if mode == "product":
        conditioning = lam * (a0 - a1) * ((b0 * c0 + b1 * c1) / 3.0 + (b0 * c1 + b1 * c0) / 6.0)
        coverage = lam * (b0 - b1) * ((a0 * c0 + a1 * c1) / 3.0 + (a0 * c1 + a1 * c0) / 6.0)
        pair = lam * (c0 - c1) * ((a0 * b0 + a1 * b1) / 3.0 + (a0 * b1 + a1 * b0) / 6.0)
    elif mode == "output_only":
        conditioning = lam * 0.5 * (b0 + b1) * (a0 - a1)
        coverage = lam * 0.5 * (a0 + a1) * (b0 - b1)
        pair = 0.0
    elif mode == "pair_only":
        conditioning = 0.0
        coverage = 0.0
        pair = lam * (c0 - c1)
    else:
        raise ValueError(f"delta_g decomposition is not defined for excitation mode {mode!r}")
    capacity = float(reduced_score["capacity"]) - float(base_score["capacity"])
    delta_g = float(base_score["g"]) - float(reduced_score["g"])
    component_sum = conditioning + coverage + pair + capacity
    if not math.isclose(delta_g, component_sum, rel_tol=1e-8, abs_tol=1e-8):
        raise RuntimeError(
            f"delta_g decomposition does not reconstruct: delta_g={delta_g:.10g}, sum={component_sum:.10g}"
        )
    return {
        "delta_g": delta_g,
        "conditioning_contribution": float(conditioning),
        "coverage_contribution": float(coverage),
        "pair_contribution": float(pair),
        "capacity_contribution": float(capacity),
    }


def load_calibration_bundle(path: str | Path | None) -> dict | None:
    if path is None:
        return None
    bundle = read_json(path)
    if int(bundle.get("version", 1)) < MIN_CALIBRATION_BUNDLE_VERSION:
        raise ValueError(
            "Calibration bundle predates the composition-blind v4 protocol "
            "(no composition offsets, pair-level excitation); regenerate it with fig00_calibration.py"
        )
    if bundle.get("composition_offsets"):
        raise ValueError(
            "Calibration bundle carries composition offsets; the v4 score is composition-blind by design"
        )
    return bundle


def calibration_lambda_offset(lam: float, lambda_curve: dict[str, float]) -> float:
    if not lambda_curve:
        return 0.0
    if lam <= 0.0:
        raise ValueError("Calibration lambda interpolation requires lambda > 0")
    levels = sorted((float(key), float(value)) for key, value in lambda_curve.items())
    for level, value in levels:
        if math.isclose(lam, level, rel_tol=1e-10, abs_tol=1e-12):
            return value
    minimum = levels[0][0]
    maximum = levels[-1][0]
    if lam < minimum or lam > maximum:
        raise ValueError(
            f"lambda={lam:.8g} is outside the calibrated range [{minimum:.8g}, {maximum:.8g}]"
        )
    log_levels = np.log([level for level, _ in levels])
    values = [value for _, value in levels]
    return float(np.interp(math.log(lam), log_levels, values))


def calibrated_capacity(
    raw_capacity: float,
    lam: float,
    calibration_bundle: dict | None,
) -> float:
    """Map the raw min-norm interpolation proxy into score units.

    Exactly two dev-fitted 1-D calibration curves are applied (semi-empirical,
    frozen before any test run): a global log-log shape curve and a lambda
    scaling curve, plus a single global unit scale. The composition never
    enters: all composition discrimination must come from the structural
    excitation and capacity terms themselves.
    """
    if calibration_bundle is None:
        return raw_capacity
    shape = calibration_bundle.get("shape_curve", {"intercept": 0.0, "slope": 1.0})
    reference = calibration_bundle.get("relative_reference", {"log_proxy": math.log(max(raw_capacity, 1e-8))})
    lambda_curve = calibration_bundle.get("lambda_curve", {})
    log_proxy = math.log(max(raw_capacity, 1e-8))
    log_scale = shape["slope"] * (log_proxy - reference["log_proxy"])
    log_scale += calibration_lambda_offset(lam, lambda_curve)
    score_capacity_scale = float(calibration_bundle.get("score_capacity_scale", 1.0))
    return float(math.exp(log_scale) * score_capacity_scale)


def g_score(
    dataset: GroupDataset,
    p: int,
    lam: float,
    key_frequencies: Iterable[int] | None = None,
    calibration_bundle: dict | None = None,
    excitation_mode: str | None = None,
) -> dict[str, float | str]:
    if int(p) != int(dataset.group.order):
        raise ValueError(f"Score modulus/order mismatch: received p={p}, dataset order={dataset.group.order}")
    target_order = dataset.metadata.get("target_order")
    if target_order is not None and int(target_order) != int(dataset.group.order):
        raise ValueError("g_score only supports full group-operation datasets whose target order matches the group order")
    if excitation_mode is None:
        excitation_mode = DEFAULT_EXCITATION_MODE
    if calibration_bundle is not None and "excitation_mode" in calibration_bundle:
        excitation_mode = str(calibration_bundle["excitation_mode"])
    excitation_spectral = spectral_excitation(dataset, key_frequencies=key_frequencies)
    coverage_ratio = output_effective_support_ratio(dataset)
    excitation_output = excitation_spectral * coverage_ratio
    excitation_pair = pair_excitation(dataset)
    excitation_value = combined_excitation(excitation_pair, excitation_output, mode=excitation_mode)
    raw_capacity = capacity_shape(dataset)
    capacity_value = calibrated_capacity(raw_capacity, lam=lam, calibration_bundle=calibration_bundle)
    score = lam * excitation_value - capacity_value
    return {
        "p": float(p),
        "lambda": float(lam),
        "excitation_spectral": float(excitation_spectral),
        "coverage_ratio": float(coverage_ratio),
        "excitation_output": float(excitation_output),
        "excitation_pair": float(excitation_pair),
        "excitation_mode": excitation_mode,
        "excitation": float(excitation_value),
        "capacity_raw": float(raw_capacity),
        "capacity": float(capacity_value),
        "g": float(score),
        "power": float(fourier_power_baseline(dataset, key_frequencies=key_frequencies)),
        "lambda_star": float(lambda_star_from_terms(excitation_value, capacity_value)),
    }
