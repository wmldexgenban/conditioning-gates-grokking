"""Capstone non-spectral task: overlapping-conjunction composition.

Reviewer #6 objects that sparse parity is still a known sparse WALSH construction,
so the mechanism has only been shown on tasks whose generalizing solution is a
closed-form sparse spectral object. This task breaks that: the generalizing
features are OVERLAPPING conjunctions (AND of shared bit pairs), which are
NON-ORTHOGONAL. The conditioning measure is the minimum eigenvalue of the design
Gram over those non-orthogonal features -- a genuinely non-trivial quantity that is
NOT "is this character present" (the Gram is non-diagonal even at the uniform
distribution, unlike Walsh/Fourier where uniform gives a perfectly-conditioned
identity). This tests that the theory (conditioning of the GENERALIZING features,
in whatever basis, sets the timescale) is basis-agnostic, not a property of group
characters.

Target: y = (b0 AND b1) XOR (b1 AND b2) XOR (b2 AND b3), a function of 4 "signal"
bits embedded among d bits (the rest are i.i.d. fair distractors). The circuit must
(a) select the 4 signal bits among d and (b) resolve the correlated-conjunction
structure. Composition is controlled by the distribution over the 16 signal-bit
configurations; every config kept present => full-rank => identifiability fixed.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
import numpy as np

SIGNAL_BITS = (0, 1, 2, 3)  # b0..b3
# overlapping conjunctions sharing bits -> non-orthogonal generalizing features
CONJ_PAIRS = ((0, 1), (1, 2), (2, 3))  # phi1=b0&b1, phi2=b1&b2, phi3=b2&b3


@dataclass
class CompositionDataset:
    inputs: np.ndarray   # (n, n_bits) in {0,1}
    labels: np.ndarray   # (n,) in {0,1}
    n_bits: int
    seed: int


def _conj_features(signal_bits_vals: np.ndarray) -> np.ndarray:
    """signal_bits_vals: (n,4) in {0,1}; return (n,3) conjunction features in {0,1}."""
    cols = []
    for a, b in CONJ_PAIRS:
        cols.append((signal_bits_vals[:, a] & signal_bits_vals[:, b]))
    return np.stack(cols, axis=1)


def label_from_signal(signal_bits_vals: np.ndarray) -> np.ndarray:
    phi = _conj_features(signal_bits_vals)  # (n,3)
    return np.mod(phi.sum(axis=1), 2)


def conj_design_matrix(inputs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Design over the NON-ORTHOGONAL generalizing features: the 3 conjunctions and
    their non-empty products (2^3-1 = 7 columns), evaluated in {+1,-1}. This mirrors
    the support-character design of parity but the base features are correlated, so
    the Gram is non-diagonal."""
    sig = inputs[:, list(SIGNAL_BITS)]
    phi = _conj_features(sig)  # (n,3) in {0,1}
    phi_pm = 1.0 - 2.0 * phi   # {0,1}->{+1,-1}
    cols = []
    for r in range(1, 4):
        for combo in combinations(range(3), r):
            # product of the selected conjunction features (in +-1)
            prod = np.prod(phi_pm[:, list(combo)], axis=1)
            cols.append(prod)
    M = np.stack(cols, axis=1)
    if normalize:
        M = M / np.sqrt(M.shape[1])
    return M


def composition_conditioning(inputs: np.ndarray, ridge: float = 1e-8) -> float:
    """min eigenvalue of the normalized conjunction-feature design Gram."""
    M = conj_design_matrix(inputs, normalize=True)
    gram = (M.T @ M) / max(len(inputs), 1)
    return float(np.linalg.eigvalsh(gram).min() + ridge)


def config_rank(inputs: np.ndarray) -> dict:
    """Identifiability: rank of the conjunction design + how many of the 16 signal
    configs are present."""
    M = conj_design_matrix(inputs, normalize=False)
    rank = int(np.linalg.matrix_rank(M))
    sig = inputs[:, list(SIGNAL_BITS)]
    codes = sig @ (1 << np.arange(4))
    return {"rank": rank, "num_features": 7, "full_rank": rank == 7,
            "configs_present": int(len(np.unique(codes))), "configs_total": 16}


def build_from_config_counts(counts16: np.ndarray, n_bits: int, seed: int) -> CompositionDataset:
    """counts16: length-16 int vector = how many training rows per 4-bit signal
    config. Distractor bits i.i.d. fair. Labels from the conjunction composition."""
    rng = np.random.default_rng(seed)
    total = int(counts16.sum())
    inputs = rng.integers(0, 2, size=(total, n_bits), dtype=np.int64)
    row = 0
    for code in range(16):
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
    counts = np.bincount(codes, minlength=16).astype(np.float64)
    p = counts / counts.sum()
    pos = p > 0
    ent = -np.sum(p[pos] * np.log(p[pos]))
    return float(np.exp(ent) / 16)
