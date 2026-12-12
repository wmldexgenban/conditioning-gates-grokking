from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.common import GroupDataset
from src.matched_pairs import MatchedCandidate, build_candidates, nuisance_distance
from src.score import g_score


def shared_token_feature_matrix(dataset: GroupDataset, center: bool = True) -> np.ndarray:
    order = dataset.group.order
    matrix = np.concatenate(
        [
            np.eye(order, dtype=np.float64)[dataset.lhs],
            np.eye(order, dtype=np.float64)[dataset.rhs],
        ],
        axis=1,
    )
    matrix /= np.sqrt(2.0)
    if center:
        matrix = matrix - matrix.mean(axis=0, keepdims=True)
    return matrix


def effective_richness(dataset: GroupDataset) -> float:
    matrix = shared_token_feature_matrix(dataset, center=True)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    covariance_energy = np.maximum(np.real(singular_values) ** 2, 1e-12)
    probs = covariance_energy / covariance_energy.sum()
    entropy = -np.sum(probs * np.log(probs))
    return float(np.exp(entropy))


@dataclass
class RichnessOrthogonalPair:
    left: MatchedCandidate
    right: MatchedCandidate
    richness_left: float
    richness_right: float
    g_gap: float
    richness_gap: float
    nuisance_distance: float
    normalized_nuisance_distance: float
    max_nuisance_component_z: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "richness_left": self.richness_left,
            "richness_right": self.richness_right,
            "g_gap": self.g_gap,
            "richness_gap": self.richness_gap,
            "nuisance_distance": self.nuisance_distance,
            "normalized_nuisance_distance": self.normalized_nuisance_distance,
            "max_nuisance_component_z": self.max_nuisance_component_z,
            "richness_definition": "effective rank of centered shared-token feature covariance",
        }


def find_richness_orthogonal_pair(
    full_dataset: GroupDataset,
    train_size: int,
    lam: float,
    p: int,
    seeds: list[int],
    strategies: list[str] | None = None,
    calibration_bundle: dict | None = None,
) -> RichnessOrthogonalPair:
    strategies = strategies or ["uniform", "front_loaded", "tail_loaded", "alternating"]
    candidates = build_candidates(
        full_dataset,
        train_size,
        lam=lam,
        p=p,
        seeds=seeds,
        strategies=strategies,
        calibration_bundle=calibration_bundle,
    )
    return select_richness_orthogonal_pair(candidates)


def select_richness_orthogonal_pair(candidates: list[MatchedCandidate]) -> RichnessOrthogonalPair:
    return select_richness_orthogonal_pair_with_limits(candidates)


def select_richness_orthogonal_pair_with_limits(
    candidates: list[MatchedCandidate],
    max_normalized_nuisance: float = 2.0,
    max_nuisance_component_z: float = 1.0,
) -> RichnessOrthogonalPair:
    best_pair = None
    best_objective = -np.inf
    richness_cache = {id(candidate): effective_richness(candidate.dataset) for candidate in candidates}
    g_scale = max(float(np.std([candidate.score["g"] for candidate in candidates])), 1e-8)
    richness_scale = max(float(np.std(list(richness_cache.values()))), 1e-8)
    nuisance_keys = ["label_balance_l2", "geometry_spread", "mean_abs_gap"]
    nuisance_scales = {
        key: max(float(np.std([candidate.stats[key] for candidate in candidates])), 1e-8)
        for key in nuisance_keys
    }
    for i, left in enumerate(candidates):
        for right in candidates[i + 1 :]:
            if left.certificate.rank != right.certificate.rank:
                continue
            if left.certificate.support != right.certificate.support:
                continue
            if left.certificate.full_rank != right.certificate.full_rank:
                continue
            g_gap = left.score["g"] - right.score["g"]
            richness_gap = richness_cache[id(left)] - richness_cache[id(right)]
            if abs(g_gap) < 1e-8 or abs(richness_gap) < 1e-3:
                continue
            if np.sign(g_gap) == np.sign(richness_gap):
                continue
            raw_nuisance = nuisance_distance(left, right)
            normalized_nuisance = float(
                sum(abs(left.stats[key] - right.stats[key]) / nuisance_scales[key] for key in nuisance_keys)
            )
            component_z = max(
                abs(left.stats[key] - right.stats[key]) / nuisance_scales[key] for key in nuisance_keys
            )
            if normalized_nuisance > max_normalized_nuisance or component_z > max_nuisance_component_z:
                continue
            objective = abs(g_gap) / g_scale + abs(richness_gap) / richness_scale - normalized_nuisance
            if objective > best_objective:
                best_objective = objective
                oriented_left = left
                oriented_right = right
                if left.score["g"] < right.score["g"]:
                    oriented_left, oriented_right = right, left
                    g_gap = -g_gap
                    richness_gap = -richness_gap
                best_pair = RichnessOrthogonalPair(
                    left=oriented_left,
                    right=oriented_right,
                    richness_left=richness_cache[id(oriented_left)],
                    richness_right=richness_cache[id(oriented_right)],
                    g_gap=float(g_gap),
                    richness_gap=float(richness_gap),
                    nuisance_distance=raw_nuisance,
                    normalized_nuisance_distance=normalized_nuisance,
                    max_nuisance_component_z=float(component_z),
                )
    if best_pair is None:
        raise RuntimeError("Unable to find a richness-orthogonal matched pair")
    return best_pair


def richness_vs_g(dataset: GroupDataset, p: int, lam: float, calibration_bundle: dict | None = None) -> dict[str, float]:
    score = g_score(dataset, p=p, lam=lam, calibration_bundle=calibration_bundle)
    return {"g": score["g"], "richness": effective_richness(dataset)}
