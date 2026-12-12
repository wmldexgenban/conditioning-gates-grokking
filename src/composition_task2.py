"""A second, structurally distinct non-orthogonal composition task (P1-1).

Reviewer A's overhaul plan (P1-1, highest-leverage item): the "gated hierarchy"
(coverage is a precondition, conditioning is the timescale gate once the
precondition clears) rests on a single conjunction task
(src/composition_task.py): three PAIRWISE conjunctions in a CHAIN overlap
b0&b1, b1&b2, b2&b3 (each conjunction shares one bit with its neighbor only;
phi1 and phi3 share no bit at all). If that specific overlap graph is what
produces the two-gate picture, it could be a one-off. This module keeps the
same arity (pairwise AND, so label balance stays comparable) but changes the
overlap TOPOLOGY from a chain (path graph) to a STAR (three conjunctions all
sharing the SAME central bit): phi1=b0&b1, phi2=b0&b2, phi3=b0&b3. Now every
pair of conjunctions shares a bit (not just adjacent ones), which changes the
off-diagonal structure of the design Gram.

Target: y = (b0&b1) XOR (b0&b2) XOR (b0&b3), 4 "signal" bits (16
configurations) embedded in n_bits total (rest i.i.d. fair distractors).
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
import numpy as np

SIGNAL_BITS = (0, 1, 2, 3)  # b0..b3
# STAR overlap: all three conjunctions share the central bit b0 (vs the
# original CHAIN where each shares a bit only with its neighbor).
CONJ_PAIRS = ((0, 1), (0, 2), (0, 3))  # phi1=b0&b1, phi2=b0&b2, phi3=b0&b3
N_CONFIGS = 16  # 2^4


@dataclass
class CompositionDataset:
    inputs: np.ndarray
    labels: np.ndarray
    n_bits: int
    seed: int


def _conj_features(signal_bits_vals: np.ndarray) -> np.ndarray:
    cols = []
    for a, b in CONJ_PAIRS:
        cols.append((signal_bits_vals[:, a] & signal_bits_vals[:, b]))
    return np.stack(cols, axis=1)


def label_from_signal(signal_bits_vals: np.ndarray) -> np.ndarray:
    phi = _conj_features(signal_bits_vals)
    return np.mod(phi.sum(axis=1), 2)


def conj_design_matrix(inputs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Design over the non-orthogonal generalizing features: the 3 star-shared
    conjunctions and their non-empty products (2^3-1 = 7 columns), in {+1,-1}."""
    sig = inputs[:, list(SIGNAL_BITS)]
    phi = _conj_features(sig)
    phi_pm = 1.0 - 2.0 * phi
    cols = []
    for r in range(1, 4):
        for combo in combinations(range(3), r):
            prod = np.prod(phi_pm[:, list(combo)], axis=1)
            cols.append(prod)
    M = np.stack(cols, axis=1)
    if normalize:
        M = M / np.sqrt(M.shape[1])
    return M


def composition_conditioning(inputs: np.ndarray, ridge: float = 1e-8) -> float:
    M = conj_design_matrix(inputs, normalize=True)
    gram = (M.T @ M) / max(len(inputs), 1)
    return float(np.linalg.eigvalsh(gram).min() + ridge)


def config_rank(inputs: np.ndarray) -> dict:
    M = conj_design_matrix(inputs, normalize=False)
    rank = int(np.linalg.matrix_rank(M))
    sig = inputs[:, list(SIGNAL_BITS)]
    codes = sig @ (1 << np.arange(4))
    return {"rank": rank, "num_features": 7, "full_rank": rank == 7,
            "configs_present": int(len(np.unique(codes))), "configs_total": N_CONFIGS}


def build_from_config_counts(counts16: np.ndarray, n_bits: int, seed: int) -> CompositionDataset:
    rng = np.random.default_rng(seed)
    total = int(counts16.sum())
    inputs = rng.integers(0, 2, size=(total, n_bits), dtype=np.int64)
    row = 0
    for code in range(N_CONFIGS):
        bits = [(code >> j) & 1 for j in range(4)]
        for _ in range(int(counts16[code])):
            inputs[row, list(SIGNAL_BITS)] = bits
            row += 1
    perm = rng.permutation(total)
    inputs = inputs[perm]
    labels = label_from_signal(inputs[:, list(SIGNAL_BITS)])
    return CompositionDataset(inputs, labels, n_bits, seed)


def make_test_set(n_bits: int, size: int, seed: int) -> CompositionDataset:
    rng = np.random.default_rng(seed + 20000)
    inputs = rng.integers(0, 2, size=(size, n_bits), dtype=np.int64)
    labels = label_from_signal(inputs[:, list(SIGNAL_BITS)])
    return CompositionDataset(inputs, labels, n_bits, seed)


def config_coverage(inputs: np.ndarray) -> float:
    sig = inputs[:, list(SIGNAL_BITS)]
    codes = sig @ (1 << np.arange(4))
    counts = np.bincount(codes, minlength=N_CONFIGS).astype(np.float64)
    p = counts / counts.sum()
    pos = p > 0
    ent = -np.sum(p[pos] * np.log(p[pos]))
    return float(np.exp(ent) / N_CONFIGS)
