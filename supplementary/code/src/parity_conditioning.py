"""Walsh-basis conditioning for sparse parity — the Boolean-cube analog of the
abelian output-Fourier conditioning in :mod:`src.score`.

Motivation
----------
On ``Z/pZ`` the generalizing circuit lives on a known sparse set of Fourier
characters, and ``spectral_excitation`` measures how well a training subset
excites those directions (minimum eigenvalue of the normalized design Gram in
that basis). Sparse parity has the exact Boolean-cube mirror: the target
``chi_S(x) = (-1)^{sum_{i in S} x_i}`` and the functions a generalizing solution
must resolve are the Walsh characters supported on ``S`` — the subsets
``{chi_T : T subseteq S}``. Building the design matrix in that basis and taking
the minimum eigenvalue of its normalized Gram gives a parity ``conditioning``
that is defined identically in spirit to the group-side score, not reverse
engineered to fit the onset data.

Identifiability vs. conditioning (the same dissociation as the main paper)
--------------------------------------------------------------------------
With ``k`` support bits there are ``2^k`` distinct support-bit patterns. If every
pattern appears in the training set the Walsh design is full rank over the
``2^k - 1`` non-trivial characters — the target is *identifiable*. Skewing the
marginal over those patterns (concentrating probability mass while keeping every
pattern present) holds identifiability fixed but depresses the minimum
eigenvalue, exactly as output-skew does on the group task. This is what the
composition axis varies.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

import numpy as np


def support_characters(support: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Non-empty subsets of the support, i.e. the Walsh characters a
    generalizing parity solution must resolve. Returns ``2^k - 1`` index tuples.
    """
    chars: list[tuple[int, ...]] = []
    for r in range(1, len(support) + 1):
        for combo in combinations(sorted(support), r):
            chars.append(combo)
    return chars


def walsh_design_matrix(
    inputs: np.ndarray,
    support: tuple[int, ...],
    normalize: bool = True,
) -> np.ndarray:
    """Design matrix whose columns are the support Walsh characters evaluated on
    ``inputs`` (shape ``(n, n_bits)``, entries in {0, 1}).

    Column for subset ``T`` is ``chi_T(x) = (-1)^{sum_{i in T} x_i}``.
    """
    characters = support_characters(support)
    columns = []
    for subset in characters:
        parity = np.mod(np.sum(inputs[:, list(subset)], axis=1), 2)
        columns.append(1.0 - 2.0 * parity)  # {0,1} -> {+1,-1}
    matrix = np.stack(columns, axis=1).astype(np.float64)
    if normalize:
        matrix = matrix / np.sqrt(matrix.shape[1])
    return matrix


def parity_conditioning(
    inputs: np.ndarray,
    support: tuple[int, ...],
    ridge: float = 1e-8,
) -> float:
    """Minimum eigenvalue of the normalized support-Walsh design Gram.

    Mirrors ``src.score.spectral_excitation``: high value = the training inputs
    excite every support-character direction well (well-conditioned generalizing
    problem); near zero = some support direction is barely constrained.
    """
    matrix = walsh_design_matrix(inputs, support, normalize=True)
    gram = (matrix.T @ matrix) / max(len(inputs), 1)
    eigvals = np.linalg.eigvalsh(gram)
    return float(np.min(np.real(eigvals)) + ridge)


def support_pattern_rank(inputs: np.ndarray, support: tuple[int, ...]) -> dict:
    """Identifiability certificate: rank of the support-Walsh design over the
    ``2^k - 1`` characters, plus how many of the ``2^k`` support-bit patterns are
    present. Full rank (all patterns present) == the target is identifiable.
    """
    matrix = walsh_design_matrix(inputs, support, normalize=False)
    rank = int(np.linalg.matrix_rank(matrix))
    k = len(support)
    patterns = inputs[:, list(support)]
    codes = patterns @ (1 << np.arange(k))
    present = int(len(np.unique(codes)))
    return {
        "rank": rank,
        "num_characters": (1 << k) - 1,
        "full_rank": rank == (1 << k) - 1,
        "patterns_present": present,
        "patterns_total": 1 << k,
    }
