from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from src.common import GroupDataset


@dataclass
class FourierCertificate:
    rank: int
    num_columns: int
    full_rank: bool
    min_singular_value: float
    condition_number: float
    frequencies: list[int]
    support: list[int]

    def to_dict(self) -> dict[str, float | int | bool | list[int]]:
        return {
            "rank": self.rank,
            "num_columns": self.num_columns,
            "full_rank": self.full_rank,
            "min_singular_value": self.min_singular_value,
            "condition_number": self.condition_number,
            "frequencies": self.frequencies,
            "support": self.support,
        }


def canonical_frequencies(order: int, max_frequency: int | None = None, include_zero: bool = False) -> list[int]:
    frequencies = list(range(order))
    if not include_zero:
        frequencies = frequencies[1:]
    if max_frequency is not None:
        frequencies = [f for f in frequencies if f <= max_frequency]
    return frequencies


def output_character_matrix(
    outputs: np.ndarray,
    order: int,
    frequencies: Iterable[int] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    outputs = np.asarray(outputs, dtype=np.int64)
    freqs = list(frequencies) if frequencies is not None else canonical_frequencies(order, include_zero=True)
    omega = np.exp(2j * np.pi / order)
    matrix = np.stack([omega ** (f * outputs) for f in freqs], axis=1)
    if normalize:
        matrix = matrix / np.sqrt(len(freqs))
    return matrix


def operation_codes(dataset: GroupDataset) -> np.ndarray:
    return np.asarray(dataset.group.cayley_table[dataset.lhs, dataset.rhs], dtype=np.int64)


def pair_fourier_matrix(
    lhs: np.ndarray,
    rhs: np.ndarray,
    order: int,
    max_frequency: int | None = None,
    include_constant: bool = True,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    lhs = np.asarray(lhs, dtype=np.int64)
    rhs = np.asarray(rhs, dtype=np.int64)
    base_freqs = canonical_frequencies(order, max_frequency=max_frequency, include_zero=include_constant)
    features = []
    freq_pairs = []
    omega = np.exp(2j * np.pi / order)
    for u in base_freqs:
        for v in base_freqs:
            features.append((omega ** (u * lhs)) * (omega ** (v * rhs)))
            freq_pairs.append((u, v))
    return np.stack(features, axis=1), freq_pairs


def generalizing_design_matrix(
    dataset: GroupDataset,
    frequencies: Iterable[int] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    if not dataset.group.is_abelian:
        if frequencies is not None and len(list(frequencies)) != dataset.group.order - 1:
            raise ValueError("Non-abelian operation design uses the complete non-trivial output contrast space")
        outputs = operation_codes(dataset)
        centering = np.eye(dataset.group.order) - np.ones((dataset.group.order, dataset.group.order)) / dataset.group.order
        eigenvalues, eigenvectors = np.linalg.eigh(centering)
        contrast_basis = eigenvectors[:, eigenvalues > 1e-8]
        matrix = np.eye(dataset.group.order, dtype=np.float64)[outputs] @ contrast_basis
        if normalize:
            matrix *= np.sqrt(dataset.group.order / max(dataset.group.order - 1, 1))
        return matrix
    freqs = list(frequencies) if frequencies is not None else canonical_frequencies(dataset.group.order, include_zero=True)
    omega = np.exp(2j * np.pi / dataset.group.order)
    matrix = np.stack([(omega ** (freq * dataset.lhs)) * (omega ** (freq * dataset.rhs)) for freq in freqs], axis=1)
    if normalize:
        matrix = matrix / np.sqrt(len(freqs))
    return matrix


def spanning_certificate(
    dataset: GroupDataset,
    frequencies: Iterable[int] | None = None,
    tol: float = 1e-8,
) -> FourierCertificate:
    matrix = generalizing_design_matrix(dataset, frequencies=frequencies, normalize=True)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(singular_values > tol))
    min_sv = float(singular_values[-1]) if len(singular_values) else 0.0
    max_sv = float(singular_values[0]) if len(singular_values) else 0.0
    condition_number = float(max_sv / max(min_sv, tol)) if len(singular_values) else float("inf")
    if not dataset.group.is_abelian:
        freqs = list(range(1, dataset.group.order))
    else:
        freqs = list(frequencies) if frequencies is not None else canonical_frequencies(dataset.group.order, include_zero=True)
    return FourierCertificate(
        rank=rank,
        num_columns=matrix.shape[1],
        full_rank=rank == matrix.shape[1],
        min_singular_value=min_sv,
        condition_number=condition_number,
        frequencies=freqs,
        support=np.unique(operation_codes(dataset)).astype(int).tolist(),
    )


def matched_identifiability(left: GroupDataset, right: GroupDataset, tol: float = 1e-8) -> bool:
    left_cert = spanning_certificate(left, tol=tol)
    right_cert = spanning_certificate(right, tol=tol)
    return (
        left_cert.rank == right_cert.rank
        and left_cert.num_columns == right_cert.num_columns
        and left_cert.full_rank == right_cert.full_rank
        and left_cert.support == right_cert.support
    )


def empirical_fourier_power(dataset: GroupDataset, frequencies: Iterable[int] | None = None) -> dict[int, float]:
    outputs = operation_codes(dataset)
    hist = np.bincount(outputs, minlength=dataset.group.order).astype(np.float64)
    hist = hist / max(hist.sum(), 1.0)
    matrix = output_character_matrix(np.arange(dataset.group.order), dataset.group.order, frequencies=frequencies, normalize=False)
    mean_characters = hist @ matrix
    mean_power = np.abs(mean_characters) ** 2
    freqs = list(frequencies) if frequencies is not None else canonical_frequencies(dataset.group.order, include_zero=True)
    return {freq: float(power) for freq, power in zip(freqs, mean_power, strict=True)}


def certificate_distance(left: GroupDataset, right: GroupDataset) -> dict[str, float]:
    left_cert = spanning_certificate(left)
    right_cert = spanning_certificate(right)
    return {
        "rank_gap": float(abs(left_cert.rank - right_cert.rank)),
        "min_sv_gap": abs(left_cert.min_singular_value - right_cert.min_singular_value),
        "condition_gap": abs(left_cert.condition_number - right_cert.condition_number),
        "support_symmetric_diff": float(len(set(left_cert.support).symmetric_difference(right_cert.support))),
    }
