"""Composition-graded sparse-parity training sets — the Boolean-cube analog of
``sample_full_rank_subset`` on the group task.

A composition is indexed by ``skew in [0, 1)`` over the ``2^k`` support-bit
patterns (``k = |support|``). ``skew = 0`` draws patterns uniformly; larger skew
concentrates probability on a few patterns via a softmax over graded logits,
mirroring the output-skew construction in :mod:`src.group_tasks`. A repair step
guarantees every support pattern is present so the Walsh design stays full rank
(identifiability held fixed); only the *conditioning* (minimum eigenvalue) moves
with skew. The non-support bits are always drawn i.i.d. fair, so they carry no
signal and cannot leak the label.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ParityDataset:
    inputs: np.ndarray  # (n, n_bits) in {0,1}
    labels: np.ndarray  # (n,) in {0,1}
    support: tuple[int, ...]
    n_bits: int
    skew: float
    seed: int


def _pattern_weights(num_patterns: int, skew: float, steepness: float = 8.0) -> np.ndarray:
    """Softmax weights over support patterns. skew=0 -> uniform; skew->1 ->
    concentrated. Mirrors ``_skew_weights`` on the group side."""
    if skew <= 0.0:
        return np.full(num_patterns, 1.0 / num_patterns)
    ranks = np.arange(num_patterns, dtype=np.float64) / max(num_patterns - 1, 1)
    logits = -steepness * skew * ranks
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def sample_parity_composition(
    n_bits: int,
    support: tuple[int, ...],
    train_size: int,
    seed: int,
    skew: float,
    steepness: float = 8.0,
) -> ParityDataset:
    """Draw a graded-composition parity training set with every support pattern
    present (full-rank Walsh certificate) at any skew."""
    rng = np.random.default_rng(seed)
    k = len(support)
    num_patterns = 1 << k
    if train_size < num_patterns:
        raise ValueError(f"train_size {train_size} < number of support patterns {num_patterns}")

    weights = _pattern_weights(num_patterns, skew, steepness)
    # Permute pattern-to-rank assignment by seed so skew does not always favor
    # the same pattern; keeps the construction from privileging pattern 0.
    order = rng.permutation(num_patterns)
    permuted_weights = np.empty_like(weights)
    permuted_weights[order] = weights

    counts = np.floor(permuted_weights * train_size).astype(np.int64)
    counts = np.maximum(counts, 1)  # guarantee every pattern present -> full rank
    # Fix rounding so counts sum to train_size exactly.
    while counts.sum() > train_size:
        idx = int(np.argmax(counts))
        if counts[idx] > 1:
            counts[idx] -= 1
        else:
            break
    while counts.sum() < train_size:
        counts[int(np.argmax(permuted_weights))] += 1

    inputs = rng.integers(0, 2, size=(train_size, n_bits), dtype=np.int64)
    support_list = list(support)
    row = 0
    for pattern_code in range(num_patterns):
        bits = [(pattern_code >> j) & 1 for j in range(k)]
        for _ in range(int(counts[pattern_code])):
            inputs[row, support_list] = bits
            row += 1
    # rows already fill exactly train_size; shuffle so order carries no info
    perm = rng.permutation(train_size)
    inputs = inputs[perm]
    labels = np.mod(np.sum(inputs[:, support_list], axis=1), 2)
    return ParityDataset(
        inputs=inputs,
        labels=labels,
        support=support,
        n_bits=n_bits,
        skew=float(skew),
        seed=int(seed),
    )


def make_test_set(n_bits: int, support: tuple[int, ...], size: int, seed: int) -> ParityDataset:
    """Uniform held-out test set (fair i.i.d. bits) for measuring generalization."""
    rng = np.random.default_rng(seed + 10_000)
    inputs = rng.integers(0, 2, size=(size, n_bits), dtype=np.int64)
    labels = np.mod(np.sum(inputs[:, list(support)], axis=1), 2)
    return ParityDataset(inputs, labels, support, n_bits, skew=-1.0, seed=seed)
