from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.common import GroupDataset
from src.group_tasks import build_full_dataset, modular_addition_group
from src.train_grok import GrokkingTransformer, predict_dataset


COMPETITION_DISAGREEMENT_FRACTIONS = {
    "shortcut_strong": 0.0,
    "shortcut_favoring": 0.125,
    "balanced": 0.25,
    "true_favoring": 0.375,
    "true_strong": 0.5,
}


@dataclass
class CompetitionBundle:
    full_dataset: GroupDataset
    shortcut_labels: np.ndarray


@dataclass
class CompetitionSplit:
    eligible_train_indices: np.ndarray
    challenge_dataset: GroupDataset
    challenge_shortcut_labels: np.ndarray


def build_competition_bundle(p: int, favored_outputs: list[int] | None = None) -> CompetitionBundle:
    if favored_outputs is None and p % 2 != 0:
        raise ValueError("The default competition construction requires an even modulus for exact binary balance")
    group = modular_addition_group(p)
    full_dataset = build_full_dataset(group)
    favored_outputs = favored_outputs or list(range(p // 2))
    true_labels = np.asarray([1 if target in favored_outputs else 0 for target in full_dataset.target], dtype=np.int64)
    shortcut_labels = np.asarray([1 if lhs < (p // 2) else 0 for lhs in full_dataset.lhs], dtype=np.int64)
    dataset = GroupDataset(group=group, lhs=full_dataset.lhs, rhs=full_dataset.rhs, target=true_labels, indices=full_dataset.indices)
    dataset.metadata.update({"target_order": 2, "task": "competition_binary"})
    return CompetitionBundle(full_dataset=dataset, shortcut_labels=shortcut_labels)


def sample_competition_subset(
    bundle: CompetitionBundle,
    size: int,
    seed: int,
    composition: str = "true_favoring",
    eligible_indices: np.ndarray | None = None,
) -> GroupDataset:
    if composition not in COMPETITION_DISAGREEMENT_FRACTIONS:
        raise ValueError(f"Unknown competition composition: {composition}")
    eligible_mask = np.ones(len(bundle.full_dataset), dtype=bool)
    if eligible_indices is not None:
        eligible_mask[:] = False
        eligible_mask[np.asarray(eligible_indices, dtype=np.int64)] = True
    if size > int(eligible_mask.sum()):
        raise ValueError("Competition subset size cannot exceed the eligible training pool")
    rng = np.random.default_rng(seed)
    align = bundle.full_dataset.target == bundle.shortcut_labels
    disagreement_fraction = COMPETITION_DISAGREEMENT_FRACTIONS[composition]
    disagreement_size = int(round(size * disagreement_fraction))
    aligned_size = size - disagreement_size
    indices = np.sort(
        np.concatenate(
            [
                _sample_binary_stratum(bundle, align & eligible_mask, aligned_size, rng),
                _sample_binary_stratum(bundle, ~align & eligible_mask, disagreement_size, rng),
            ]
        )
    )
    subset = bundle.full_dataset.subset(indices)
    actual_disagreement = float(np.mean(subset.target != bundle.shortcut_labels[indices]))
    subset.metadata.update(
        {
            "composition": composition,
            "target_order": 2,
            "shortcut_disagreement_fraction": actual_disagreement,
            "shortcut_training_accuracy": 1.0 - actual_disagreement,
        }
    )
    return subset


def build_competition_split(
    bundle: CompetitionBundle,
    challenge_size: int,
    seed: int = 0,
) -> CompetitionSplit:
    if challenge_size <= 0 or challenge_size % 2 != 0:
        raise ValueError("Competition challenge_size must be a positive even number")
    rng = np.random.default_rng(seed)
    disagreement = bundle.full_dataset.target != bundle.shortcut_labels
    challenge_indices = _sample_binary_stratum(bundle, disagreement, challenge_size, rng)
    challenge_indices = np.sort(challenge_indices)
    eligible = np.setdiff1d(np.arange(len(bundle.full_dataset)), challenge_indices)
    challenge = bundle.full_dataset.subset(challenge_indices)
    challenge.metadata.update({"target_order": 2, "task": "competition_common_challenge"})
    return CompetitionSplit(
        eligible_train_indices=eligible,
        challenge_dataset=challenge,
        challenge_shortcut_labels=bundle.shortcut_labels[challenge_indices],
    )


def _sample_binary_stratum(
    bundle: CompetitionBundle,
    mask: np.ndarray,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if size == 0:
        return np.asarray([], dtype=np.int64)
    target_quotas = [size // 2, size - (size // 2)]
    selected = []
    for target, quota in enumerate(target_quotas):
        pool = np.flatnonzero(mask & (bundle.full_dataset.target == target))
        if quota > len(pool):
            raise ValueError(
                f"Requested {quota} examples from competition stratum target={target}, "
                f"but only {len(pool)} are available"
            )
        selected.extend(rng.choice(pool, size=quota, replace=False).tolist())
    return np.asarray(selected, dtype=np.int64)


def challenge_subset(dataset: GroupDataset, shortcut_labels: np.ndarray) -> tuple[GroupDataset, np.ndarray]:
    challenge_mask = dataset.target != shortcut_labels
    challenge = dataset.subset(np.flatnonzero(challenge_mask))
    challenge.metadata.update({"target_order": 2, "task": "competition_challenge"})
    return challenge, shortcut_labels[challenge_mask]


def evaluate_circuit_preference(
    model: GrokkingTransformer,
    eval_dataset: GroupDataset,
    shortcut_labels: np.ndarray,
) -> dict[str, Any]:
    full_predictions = predict_dataset(model, eval_dataset)
    challenge_dataset, challenge_shortcut = challenge_subset(eval_dataset, shortcut_labels)
    challenge_predictions = predict_dataset(model, challenge_dataset)
    full_true_acc = float(np.mean(full_predictions == eval_dataset.target))
    full_shortcut_acc = float(np.mean(full_predictions == shortcut_labels))
    challenge_true_acc = float(np.mean(challenge_predictions == challenge_dataset.target))
    challenge_shortcut_acc = float(np.mean(challenge_predictions == challenge_shortcut))
    if challenge_true_acc > challenge_shortcut_acc:
        winner = "true_circuit"
    elif challenge_true_acc < challenge_shortcut_acc:
        winner = "shortcut_circuit"
    else:
        winner = "tie"
    return {
        "full_true_acc": full_true_acc,
        "full_shortcut_acc": full_shortcut_acc,
        "challenge_true_acc": challenge_true_acc,
        "challenge_shortcut_acc": challenge_shortcut_acc,
        "winner": winner,
        "challenge_size": int(len(challenge_dataset)),
    }
