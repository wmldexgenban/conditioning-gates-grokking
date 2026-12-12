from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.common import GroupDataset
from src.group_tasks import dataset_statistics, sample_full_rank_subset, sample_training_subset
from src.identifiability import FourierCertificate, spanning_certificate
from src.onset import detect_onset
from src.score import g_score
from src.train_grok import TransformerConfig, train_model


@dataclass
class MatchedCandidate:
    dataset: GroupDataset
    certificate: FourierCertificate
    stats: dict[str, float]
    score: dict[str, float]
    seed: int
    strategy: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "strategy": self.strategy,
            "certificate": self.certificate.to_dict(),
            "stats": self.stats,
            "score": self.score,
            "indices": self.dataset.indices.tolist(),
        }


@dataclass
class ScreenedCandidate:
    candidate: MatchedCandidate
    onset_step: int | None
    censored: bool
    max_test_acc: float
    final_test_acc: float

    def to_dict(self) -> dict[str, Any]:
        payload = self.candidate.to_dict()
        payload.update(
            {
                "onset_step": self.onset_step,
                "censored": self.censored,
                "max_test_acc": self.max_test_acc,
                "final_test_acc": self.final_test_acc,
            }
        )
        return payload


def build_candidates(
    full_dataset: GroupDataset,
    train_size: int,
    lam: float,
    p: int,
    seeds: list[int],
    strategies: list[str],
    scheme: str = "output",
    calibration_bundle: dict | None = None,
) -> list[MatchedCandidate]:
    candidates = []
    for strategy in strategies:
        for seed in seeds:
            subset = sample_training_subset(full_dataset, size=train_size, seed=seed, strategy=strategy, scheme=scheme)
            certificate = spanning_certificate(subset)
            stats = dataset_statistics(subset)
            score = g_score(subset, p=p, lam=lam, calibration_bundle=calibration_bundle)
            candidates.append(
                MatchedCandidate(
                    dataset=subset,
                    certificate=certificate,
                    stats=stats,
                    score=score,
                    seed=seed,
                    strategy=strategy,
                )
            )
    return candidates


def build_fullrank_candidates(
    full_dataset: GroupDataset,
    train_size: int,
    lam: float,
    p: int,
    seeds: list[int],
    skews: list[float],
    axes: list[str],
    calibration_bundle: dict | None = None,
) -> list[MatchedCandidate]:
    """Graded certificate-constrained candidates: every candidate is full rank
    by construction, so any pair has an identical spanning certificate and the
    only remaining contrast axes are skew (structural) and nuisance stats."""
    candidates = []
    for axis in axes:
        for skew in skews:
            for seed in seeds:
                subset = sample_full_rank_subset(full_dataset, size=train_size, seed=seed, skew=skew, axis=axis)
                candidates.append(
                    MatchedCandidate(
                        dataset=subset,
                        certificate=spanning_certificate(subset),
                        stats=dataset_statistics(subset),
                        score=g_score(subset, p=p, lam=lam, calibration_bundle=calibration_bundle),
                        seed=seed,
                        strategy=str(subset.metadata.get("composition", f"fullrank_{axis}")) + f"_s{skew:g}",
                    )
                )
    return candidates


def nuisance_distance(left: MatchedCandidate, right: MatchedCandidate) -> float:
    keys = ["label_balance_l2", "geometry_spread", "mean_abs_gap"]
    return float(sum(abs(left.stats[k] - right.stats[k]) for k in keys))


def find_best_matched_pair(
    candidates: list[MatchedCandidate],
    min_score_gap: float = 1e-4,
    max_nuisance_distance: float = 0.5,
) -> tuple[MatchedCandidate, MatchedCandidate] | None:
    best_pair = None
    best_objective = -np.inf
    for i, left in enumerate(candidates):
        for right in candidates[i + 1 :]:
            if left.strategy == right.strategy and left.seed == right.seed:
                continue
            if left.certificate.rank != right.certificate.rank:
                continue
            if left.certificate.full_rank != right.certificate.full_rank:
                continue
            if left.certificate.support != right.certificate.support:
                continue
            nuisance = nuisance_distance(left, right)
            if nuisance > max_nuisance_distance:
                continue
            score_gap = abs(left.score["g"] - right.score["g"])
            if score_gap < min_score_gap:
                continue
            objective = score_gap - nuisance
            if objective > best_objective:
                best_objective = objective
                best_pair = (left, right)
    return best_pair


def build_teaser_pair(
    full_dataset: GroupDataset,
    train_size: int,
    lam: float,
    p: int,
    seeds: list[int],
    skews: list[float] | None = None,
    axes: list[str] | None = None,
    calibration_bundle: dict | None = None,
) -> tuple[MatchedCandidate, MatchedCandidate]:
    skews = [float(v) for v in (skews or [0.0, 0.5, 1.0])]
    axes = [str(v) for v in (axes or ["output", "token"])]
    candidates = build_fullrank_candidates(
        full_dataset,
        train_size,
        lam=lam,
        p=p,
        seeds=seeds,
        skews=skews,
        axes=axes,
        calibration_bundle=calibration_bundle,
    )
    pair = find_best_matched_pair(candidates)
    if pair is None:
        raise RuntimeError("Failed to find a matched-identifiability pair under the current search budget")
    return pair


def screen_candidates_for_logo(
    candidates: list[MatchedCandidate],
    full_dataset: GroupDataset,
    lam: float,
    trainer_config: TransformerConfig,
    onset_threshold: float,
    onset_window: int,
    top_k: int = 6,
) -> list[ScreenedCandidate]:
    screened = []
    ranked_candidates = sorted(candidates, key=lambda item: item.score["g"], reverse=True)[:top_k]
    for candidate in ranked_candidates:
        mask = np.ones(len(full_dataset), dtype=bool)
        mask[candidate.dataset.indices] = False
        test_dataset = full_dataset.subset(np.flatnonzero(mask))
        config = TransformerConfig(**{**trainer_config.__dict__, "seed": candidate.seed, "weight_decay": lam})
        _, history = train_model(candidate.dataset, test_dataset=test_dataset, config=config)
        onset = detect_onset(history.eval_steps, history.test_acc, threshold=onset_threshold, window=onset_window)
        screened.append(
            ScreenedCandidate(
                candidate=candidate,
                onset_step=onset.onset_step,
                censored=onset.censored,
                max_test_acc=float(max(history.test_acc)),
                final_test_acc=float(history.test_acc[-1]),
            )
        )
    return screened


def select_logo_candidate(
    candidates: list[MatchedCandidate],
    full_dataset: GroupDataset,
    lam: float,
    trainer_config: TransformerConfig,
    onset_threshold: float,
    onset_window: int,
    top_k: int = 6,
) -> tuple[MatchedCandidate, list[ScreenedCandidate]]:
    screened = screen_candidates_for_logo(
        candidates=candidates,
        full_dataset=full_dataset,
        lam=lam,
        trainer_config=trainer_config,
        onset_threshold=onset_threshold,
        onset_window=onset_window,
        top_k=top_k,
    )
    uncensored = [item for item in screened if not item.censored and item.onset_step is not None]
    if uncensored:
        chosen = sorted(uncensored, key=lambda item: (item.onset_step, -item.candidate.score["g"]))[0]
        return chosen.candidate, screened
    chosen = sorted(screened, key=lambda item: (item.max_test_acc, item.candidate.score["g"]), reverse=True)[0]
    return chosen.candidate, screened


def select_logo_candidate_by_score(
    candidates: list[MatchedCandidate],
    strategy: str | None = None,
    subset_seed: int | None = None,
) -> MatchedCandidate:
    eligible = [
        candidate
        for candidate in candidates
        if candidate.certificate.full_rank
        and (strategy is None or candidate.strategy == strategy)
        and (subset_seed is None or candidate.seed == subset_seed)
    ]
    if not eligible:
        raise RuntimeError("No full-rank LOGO candidate matches the frozen selection constraints")
    return max(
        eligible,
        key=lambda candidate: (
            candidate.score["g"],
            -candidate.stats["label_balance_l2"],
            -candidate.seed,
        ),
    )
