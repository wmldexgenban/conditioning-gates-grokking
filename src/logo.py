from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.common import GroupDataset
from src.group_tasks import dataset_statistics, group_example_indices
from src.identifiability import (
    canonical_frequencies,
    generalizing_design_matrix,
    spanning_certificate,
)
from src.onset import detect_onset
from src.score import decompose_delta_g, g_score
from src.stats_utils import restricted_mean_survival_time
from src.train_grok import TransformerConfig, train_model


LOGO_RESULT_SCHEMA_VERSION = 5


@dataclass
class LogoRecord:
    group_name: str
    group_size: int
    onset_step: int | None
    censored: bool
    duration: float
    event: int
    base_onset_step: float | None
    base_censored: bool
    delta_onset: float | None
    delta_duration: float
    criticality_rmst: float
    event_rate: float
    delta_g: float
    delta_power: float
    conditioning_contribution: float
    coverage_contribution: float
    pair_contribution: float
    capacity_contribution: float
    certificate_changed: bool
    group_g: float
    group_power: float
    stats: dict[str, float]
    replicates: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_name": self.group_name,
            "group_size": self.group_size,
            "onset_step": self.onset_step,
            "censored": self.censored,
            "duration": self.duration,
            "event": self.event,
            "base_onset_step": self.base_onset_step,
            "base_censored": self.base_censored,
            "delta_onset": self.delta_onset,
            "delta_duration": self.delta_duration,
            "criticality_rmst": self.criticality_rmst,
            "event_rate": self.event_rate,
            "delta_g": self.delta_g,
            "delta_power": self.delta_power,
            "conditioning_contribution": self.conditioning_contribution,
            "coverage_contribution": self.coverage_contribution,
            "pair_contribution": self.pair_contribution,
            "capacity_contribution": self.capacity_contribution,
            "certificate_changed": self.certificate_changed,
            "group_g": self.group_g,
            "group_power": self.group_power,
            "stats": self.stats,
            "replicates": self.replicates,
        }


def _weakest_mode_leverage(dataset: GroupDataset, p: int) -> np.ndarray:
    """Per-example leverage on the weakest-conditioned output-Fourier direction.

    The excitation_output score is governed by the minimum eigenvalue of the
    normalized generalizing Gram matrix. Removing the examples that load most
    heavily on the corresponding eigenvector is the most direct way to depress
    output-Fourier conditioning; leverage ranks examples by that load.
    """
    frequencies = canonical_frequencies(p, include_zero=False)
    matrix = generalizing_design_matrix(dataset, frequencies=frequencies, normalize=True)
    gram = (matrix.conj().T @ matrix) / max(len(dataset), 1)
    _, eigenvectors = np.linalg.eigh(gram)
    weakest = eigenvectors[:, 0]
    return np.abs(matrix @ weakest) ** 2


def _rank_preserving_removal(
    dataset: GroupDataset,
    remove_indices: np.ndarray,
    leverage: np.ndarray,
    base_rank: int,
    base_support: list[int],
) -> tuple[np.ndarray, bool]:
    """Repair a candidate removal so the reduced dataset keeps the base certificate.

    The dose grid targets the highest-leverage examples, which can push the
    reduced design below full rank. To keep *identifiability fixed while only
    conditioning varies*, we swap the highest-leverage offending removals back in
    and remove low-leverage replacements instead, holding the removal budget
    constant. Returns (repaired_indices, preserved) where preserved records
    whether the base certificate (rank AND support) was recovered.
    """
    n = len(dataset)
    remove = [int(i) for i in remove_indices]
    for _ in range(len(remove) + 1):
        mask = np.ones(n, dtype=bool)
        mask[remove] = False
        certificate = spanning_certificate(dataset.subset(np.flatnonzero(mask)))
        if certificate.rank == base_rank and certificate.support == base_support:
            return np.asarray(remove, dtype=np.int64), True
        drop = max(remove, key=lambda i: leverage[i])
        kept = np.setdiff1d(np.arange(n), np.asarray(remove, dtype=np.int64))
        add = int(kept[np.argsort(leverage[kept])][0])
        remove = [i for i in remove if i != drop] + [add]
    mask = np.ones(n, dtype=bool)
    mask[remove] = False
    certificate = spanning_certificate(dataset.subset(np.flatnonzero(mask)))
    preserved = certificate.rank == base_rank and certificate.support == base_support
    return np.asarray(remove, dtype=np.int64), preserved


def build_conditioning_ablation_groups(
    dataset: GroupDataset,
    p: int,
    doses: list[float],
    budget: int,
    seed: int = 0,
    preserve_certificate: bool = True,
) -> dict[str, np.ndarray]:
    """Dose-graded conditioning-ablation removals for a discriminating LOGO.

    Leave-one-*class*-out is degenerate on a symmetric full-rank base: every
    output class is exchangeable, so every removal perturbs conditioning by an
    identical amount and delta_g has no variance to rank against onset. Instead
    we remove a *fixed-size* batch of examples at graded doses. Dose ``alpha``
    fills the batch with ``round(alpha * budget)`` highest-leverage examples
    (targeting the weakest-conditioned Fourier mode) and the remainder at random.
    With rank-preserving repair on, every reduced dataset keeps the base
    certificate, so identifiability is held fixed and only conditioning varies.
    """
    leverage = _weakest_mode_leverage(dataset, p)
    order = np.argsort(-leverage)
    base_certificate = spanning_certificate(dataset)
    n = len(dataset)
    rng = np.random.default_rng(seed)
    groups: dict[str, np.ndarray] = {}
    for dose in doses:
        n_targeted = int(round(float(dose) * budget))
        n_targeted = max(0, min(budget, n_targeted))
        targeted = order[:n_targeted]
        remaining = np.setdiff1d(np.arange(n), targeted)
        n_random = budget - n_targeted
        random_fill = (
            rng.choice(remaining, size=n_random, replace=False)
            if n_random > 0
            else np.empty(0, dtype=np.int64)
        )
        candidate = np.concatenate([targeted, random_fill]).astype(np.int64)
        if preserve_certificate:
            candidate, _ = _rank_preserving_removal(
                dataset, candidate, leverage, base_certificate.rank, base_certificate.support
            )
        groups[f"dose_{dose:.3f}"] = np.sort(candidate)
    return groups


def run_logo_experiment(
    train_dataset: GroupDataset,
    test_dataset: GroupDataset,
    lam: float,
    p: int,
    trainer_config: TransformerConfig,
    group_scheme: str = "output",
    onset_threshold: float = 0.95,
    onset_window: int = 3,
    calibration_bundle: dict | None = None,
    init_seeds: list[int] | None = None,
    ablation_doses: list[float] | None = None,
    ablation_budget: int | None = None,
    ablation_seed: int = 0,
    ablation_preserve_certificate: bool = True,
) -> dict[str, Any]:
    init_seeds = list(init_seeds or [trainer_config.seed])
    if not init_seeds:
        raise ValueError("LOGO requires at least one initialization seed")
    base_runs = []
    for init_seed in init_seeds:
        runtime_config = TransformerConfig(**{**trainer_config.__dict__, "seed": init_seed})
        _, base_history = train_model(
            train_dataset,
            test_dataset=test_dataset,
            config=runtime_config,
            early_stop_onset_threshold=onset_threshold,
            early_stop_onset_window=onset_window,
        )
        base_onset = detect_onset(
            base_history.eval_steps,
            base_history.test_acc,
            threshold=onset_threshold,
            window=onset_window,
        )
        if base_onset.censored or base_onset.onset_step is None:
            raise RuntimeError(
                f"The frozen LOGO base dataset did not grok for init_seed={init_seed}; "
                "increase logo_steps or choose a dev-frozen candidate"
            )
        base_runs.append(
            {
                "init_seed": init_seed,
                "onset": base_onset,
                "onset_step": int(base_onset.onset_step),
            }
        )
    base_score = g_score(train_dataset, p=p, lam=lam, calibration_bundle=calibration_bundle)
    base_certificate = spanning_certificate(train_dataset)
    if group_scheme == "conditioning_ablation":
        if not ablation_doses:
            raise ValueError("conditioning_ablation scheme requires ablation_doses")
        budget = int(ablation_budget or max(1, round(0.07 * len(train_dataset))))
        groups = build_conditioning_ablation_groups(
            train_dataset,
            p=p,
            doses=[float(d) for d in ablation_doses],
            budget=budget,
            seed=ablation_seed,
            preserve_certificate=ablation_preserve_certificate,
        )
    else:
        groups = group_example_indices(train_dataset, scheme=group_scheme)
    records = []
    for group_name, local_indices in groups.items():
        mask = np.ones(len(train_dataset), dtype=bool)
        mask[local_indices] = False
        reduced_dataset = train_dataset.subset(np.flatnonzero(mask))
        replicate_rows = []
        for base_run in base_runs:
            runtime_config = TransformerConfig(**{**trainer_config.__dict__, "seed": base_run["init_seed"]})
            _, history = train_model(
                reduced_dataset,
                test_dataset=test_dataset,
                config=runtime_config,
                early_stop_onset_threshold=onset_threshold,
                early_stop_onset_window=onset_window,
            )
            onset = detect_onset(
                history.eval_steps,
                history.test_acc,
                threshold=onset_threshold,
                window=onset_window,
            )
            duration = onset.max_step if onset.censored or onset.onset_step is None else int(onset.onset_step)
            event = 0 if onset.censored or onset.onset_step is None else 1
            replicate_rows.append(
                {
                    "init_seed": base_run["init_seed"],
                    "base_onset_step": base_run["onset_step"],
                    "onset_step": onset.onset_step,
                    "duration": duration,
                    "event": event,
                    "censored": bool(onset.censored),
                    "delta_duration": float(duration - base_run["onset_step"]),
                }
            )
        reduced_score = g_score(reduced_dataset, p=p, lam=lam, calibration_bundle=calibration_bundle)
        removed_group = train_dataset.subset(local_indices)
        group_score = g_score(removed_group, p=p, lam=lam, calibration_bundle=calibration_bundle)
        decomposition = decompose_delta_g(base_score, reduced_score, lam=lam)
        conditioning_contribution = decomposition["conditioning_contribution"]
        coverage_contribution = decomposition["coverage_contribution"]
        pair_contribution = decomposition["pair_contribution"]
        capacity_contribution = decomposition["capacity_contribution"]
        score_delta = decomposition["delta_g"]
        reduced_certificate = spanning_certificate(reduced_dataset)
        certificate_changed = bool(
            reduced_certificate.rank != base_certificate.rank
            or reduced_certificate.support != base_certificate.support
        )
        durations = [row["duration"] for row in replicate_rows]
        events = [row["event"] for row in replicate_rows]
        reduced_rmst = restricted_mean_survival_time(durations, events, tau=trainer_config.steps)
        base_mean = float(np.mean([row["onset_step"] for row in base_runs]))
        criticality_rmst = float(reduced_rmst - base_mean)
        all_observed = all(events)
        observed_onsets = [row["onset_step"] for row in replicate_rows if row["onset_step"] is not None]
        record = LogoRecord(
            group_name=group_name,
            group_size=len(local_indices),
            onset_step=int(np.median(observed_onsets)) if all_observed else None,
            censored=not all_observed,
            duration=float(reduced_rmst),
            event=1,
            base_onset_step=base_mean,
            base_censored=False,
            delta_onset=criticality_rmst if all_observed else None,
            delta_duration=criticality_rmst,
            criticality_rmst=criticality_rmst,
            event_rate=float(np.mean(events)),
            delta_g=float(score_delta),
            delta_power=float(base_score["power"] - reduced_score["power"]),
            conditioning_contribution=float(conditioning_contribution),
            coverage_contribution=float(coverage_contribution),
            pair_contribution=float(pair_contribution),
            capacity_contribution=float(capacity_contribution),
            certificate_changed=certificate_changed,
            group_g=float(group_score["g"]),
            group_power=float(group_score["power"]),
            stats=dataset_statistics(removed_group),
            replicates=replicate_rows,
        )
        records.append(record)
    return {
        "schema_version": LOGO_RESULT_SCHEMA_VERSION,
        "base_onset": {
            "all_observed": True,
            "mean_onset_step": float(np.mean([row["onset_step"] for row in base_runs])),
            "per_seed": [
                {
                    "init_seed": row["init_seed"],
                    **row["onset"].to_dict(),
                }
                for row in base_runs
            ],
        },
        "base_score": base_score,
        "group_scheme": group_scheme,
        "ablation": (
            {
                "doses": [float(d) for d in ablation_doses],
                "budget": int(ablation_budget or max(1, round(0.07 * len(train_dataset)))),
                "seed": int(ablation_seed),
                "preserve_certificate": bool(ablation_preserve_certificate),
                "base_rank": int(base_certificate.rank),
                "base_support_size": int(len(base_certificate.support)),
            }
            if group_scheme == "conditioning_ablation"
            else None
        ),
        "records": [record.to_dict() for record in records],
    }


def logo_top_vs_random(records: list[dict[str, Any]], top_k: int = 3, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    sorted_records = sorted(records, key=lambda record: record["delta_g"], reverse=True)
    top = sorted_records[:top_k]
    sampled = rng.choice(records, size=min(top_k, len(records)), replace=False)
    top_mean = float(np.mean([record["delta_duration"] for record in top])) if top else 0.0
    random_mean = float(np.mean([record["delta_duration"] for record in sampled])) if len(sampled) else 0.0
    return {"top_mean_delta_duration": top_mean, "random_mean_delta_duration": random_mean}
