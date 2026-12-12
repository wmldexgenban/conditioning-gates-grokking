from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.common import GroupDataset, GroupSpec


def _cayley_from_operation(order: int, op: Callable[[int, int], int]) -> np.ndarray:
    table = np.zeros((order, order), dtype=np.int64)
    for i in range(order):
        for j in range(order):
            table[i, j] = op(i, j)
    return table


def cyclic_group(order: int, name: str | None = None) -> GroupSpec:
    table = _cayley_from_operation(order, lambda a, b: (a + b) % order)
    return GroupSpec(
        name=name or f"Z_{order}",
        order=order,
        elements=[str(i) for i in range(order)],
        cayley_table=table,
        is_abelian=True,
        metadata={"family": "cyclic", "modulus": order},
    )


def modular_addition_group(p: int) -> GroupSpec:
    return cyclic_group(p, name=f"Z_{p}")


def composite_mod_group(m: int) -> GroupSpec:
    return cyclic_group(m, name=f"Z_{m}")


def multiplicative_group_mod_prime(p: int) -> GroupSpec:
    primitive = _primitive_root(p)
    elements = [pow(primitive, i, p) for i in range(p - 1)]
    index = {element: i for i, element in enumerate(elements)}
    table = np.zeros((p - 1, p - 1), dtype=np.int64)
    for i, a in enumerate(elements):
        for j, b in enumerate(elements):
            table[i, j] = index[(a * b) % p]
    return GroupSpec(
        name=f"Z_{p}^*",
        order=p - 1,
        elements=[str(v) for v in elements],
        cayley_table=table,
        is_abelian=True,
        metadata={"family": "multiplicative_prime_field", "prime": p, "generator": primitive},
    )


def direct_product_group(factors: list[int]) -> GroupSpec:
    tuples = list(itertools.product(*[range(n) for n in factors]))
    index = {tup: idx for idx, tup in enumerate(tuples)}
    table = np.zeros((len(tuples), len(tuples)), dtype=np.int64)
    for i, a in enumerate(tuples):
        for j, b in enumerate(tuples):
            table[i, j] = index[tuple((x + y) % mod for (x, y, mod) in zip(a, b, factors))]
    return GroupSpec(
        name=" x ".join(f"Z_{n}" for n in factors),
        order=len(tuples),
        elements=[str(tup) for tup in tuples],
        cayley_table=table,
        is_abelian=True,
        metadata={"family": "direct_product", "factors": factors},
    )


def symmetric_group_3() -> GroupSpec:
    perms = list(itertools.permutations((0, 1, 2)))
    index = {perm: i for i, perm in enumerate(perms)}

    def compose(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
        return tuple(a[b[i]] for i in range(3))

    table = np.zeros((len(perms), len(perms)), dtype=np.int64)
    for i, a in enumerate(perms):
        for j, b in enumerate(perms):
            table[i, j] = index[compose(a, b)]
    return GroupSpec(
        name="S3",
        order=len(perms),
        elements=[str(perm) for perm in perms],
        cayley_table=table,
        is_abelian=False,
        metadata={"family": "symmetric", "degree": 3},
    )


def dihedral_group(n: int) -> GroupSpec:
    elements = [(flip, rot) for flip in (0, 1) for rot in range(n)]
    index = {element: i for i, element in enumerate(elements)}

    def compose(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
        fa, ra = a
        fb, rb = b
        if fa == 0:
            return fb, (ra + rb) % n
        return 1 - fb, (ra - rb) % n

    table = np.zeros((len(elements), len(elements)), dtype=np.int64)
    for i, a in enumerate(elements):
        for j, b in enumerate(elements):
            table[i, j] = index[compose(a, b)]
    return GroupSpec(
        name=f"D_{n}",
        order=len(elements),
        elements=[f"{'s' if flip else 'r'}{rot}" for flip, rot in elements],
        cayley_table=table,
        is_abelian=False,
        metadata={"family": "dihedral", "n": n},
    )


def build_full_dataset(group: GroupSpec) -> GroupDataset:
    lhs = []
    rhs = []
    target = []
    for a in range(group.order):
        for b in range(group.order):
            lhs.append(a)
            rhs.append(b)
            target.append(int(group.cayley_table[a, b]))
    dataset = GroupDataset(group=group, lhs=np.array(lhs), rhs=np.array(rhs), target=np.array(target))
    dataset.metadata.update(
        {
            "family": group.metadata.get("family", "unknown"),
            "order": group.order,
        }
    )
    return dataset


def group_example_indices(dataset: GroupDataset, scheme: str = "output") -> dict[str, np.ndarray]:
    buckets: dict[str, list[int]] = defaultdict(list)
    modulus = dataset.group.order
    for local_idx, (a, b, c) in enumerate(zip(dataset.lhs, dataset.rhs, dataset.target, strict=True)):
        if scheme == "output":
            key = f"out_{c}"
        elif scheme == "lhs":
            key = f"lhs_{a}"
        elif scheme == "rhs":
            key = f"rhs_{b}"
        elif scheme == "sum":
            key = f"sum_{(a + b) % modulus}"
        elif scheme == "difference":
            key = f"diff_{(a - b) % modulus}"
        elif scheme == "anti_diagonal":
            key = f"anti_{(a + 2 * b) % modulus}"
        else:
            raise ValueError(f"Unknown grouping scheme: {scheme}")
        buckets[key].append(local_idx)
    return {key: np.asarray(indices, dtype=np.int64) for key, indices in buckets.items()}


def sample_training_subset(
    dataset: GroupDataset,
    size: int,
    seed: int,
    strategy: str = "uniform",
    scheme: str = "output",
    temperature: float = 1.0,
) -> GroupDataset:
    rng = np.random.default_rng(seed)
    total = len(dataset)
    if size >= total:
        return dataset
    if strategy == "uniform":
        indices = np.sort(rng.choice(total, size=size, replace=False))
        sampled = dataset.subset(indices)
        sampled.metadata.update({"composition": strategy, "seed": seed})
        return sampled

    grouped = group_example_indices(dataset, scheme=scheme)
    keys = sorted(grouped, key=_group_key_sort_key)
    scores = np.arange(1, len(keys) + 1, dtype=np.float64)
    if strategy == "front_loaded":
        weights = np.exp(-scores / max(temperature, 1e-6))
    elif strategy == "tail_loaded":
        weights = np.exp(scores / max(temperature, 1e-6))
    elif strategy == "alternating":
        weights = np.array([2.0 if i % 2 == 0 else 0.5 for i in range(len(keys))], dtype=np.float64)
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")
    weights = weights / weights.sum()
    chosen = []
    while len(chosen) < size:
        group_key = rng.choice(keys, p=weights)
        available = np.setdiff1d(grouped[group_key], np.asarray(chosen, dtype=np.int64), assume_unique=False)
        if len(available) == 0:
            weights[keys.index(group_key)] = 0.0
            if weights.sum() == 0.0:
                break
            weights /= weights.sum()
            continue
        chosen.append(int(rng.choice(available)))
    indices = np.sort(np.asarray(chosen[:size], dtype=np.int64))
    sampled = dataset.subset(indices)
    sampled.metadata.update({"composition": strategy, "scheme": scheme, "seed": seed})
    return sampled


def _skew_weights(num_buckets: int, skew: float, steepness: float = 8.0) -> np.ndarray:
    if not 0.0 <= skew <= 1.0:
        raise ValueError(f"skew must lie in [0, 1], got {skew}")
    positions = np.arange(num_buckets, dtype=np.float64) / max(num_buckets - 1, 1)
    return np.exp(-float(skew) * steepness * positions)


def _allocate_quotas(total: int, weights: np.ndarray, floor: int, caps: np.ndarray) -> np.ndarray:
    num = len(weights)
    caps = np.asarray(caps, dtype=np.int64)
    quotas = np.full(num, floor, dtype=np.int64)
    if np.any(quotas > caps):
        raise ValueError("floor exceeds bucket capacity")
    remaining = total - int(quotas.sum())
    if remaining < 0:
        raise ValueError(f"total={total} is below the floor allocation {quotas.sum()}")
    while remaining > 0:
        active = quotas < caps
        if not active.any():
            raise ValueError("cannot allocate: all buckets at capacity")
        w = np.where(active, weights, 0.0)
        share = w / w.sum()
        add = np.minimum(np.floor(share * remaining).astype(np.int64), caps - quotas)
        if add.sum() == 0:
            for idx in np.argsort(-w):
                if remaining <= 0:
                    break
                if quotas[idx] < caps[idx]:
                    quotas[idx] += 1
                    remaining -= 1
            continue
        quotas += add
        remaining = total - int(quotas.sum())
    return quotas


def sample_full_rank_subset(
    dataset: GroupDataset,
    size: int,
    seed: int,
    skew: float = 0.0,
    axis: str = "output",
    steepness: float = 8.0,
    min_per_output: int = 1,
) -> GroupDataset:
    """Sample a training subset with a guaranteed full-rank spanning certificate.

    Every output class keeps at least ``min_per_output`` examples, which makes the
    Fourier design full rank by construction, so subsets at different ``skew``
    levels have matched coverage. ``axis="output"`` skews the output-class
    histogram; ``axis="token"`` keeps the output histogram uniform and skews the
    lhs-token histogram inside each output class instead.
    """
    from src.identifiability import spanning_certificate

    order = dataset.group.order
    if size < order * min_per_output:
        raise ValueError(f"size={size} cannot cover all {order} output classes with min_per_output={min_per_output}")
    if size > len(dataset):
        raise ValueError(f"size={size} exceeds dataset size {len(dataset)}")
    rng = np.random.default_rng(seed)
    grouped = group_example_indices(dataset, scheme="output")
    keys = sorted(grouped, key=_group_key_sort_key)
    if len(keys) != order:
        raise ValueError("full-rank sampling requires every output class to be present in the source dataset")
    caps = np.array([len(grouped[key]) for key in keys], dtype=np.int64)

    if axis == "output":
        weights = _skew_weights(order, skew, steepness=steepness)
        quotas = _allocate_quotas(size, weights, floor=min_per_output, caps=caps)
        chosen: list[int] = []
        for key, quota in zip(keys, quotas, strict=True):
            picked = rng.choice(grouped[key], size=int(quota), replace=False)
            chosen.extend(int(idx) for idx in picked)
        chosen = _repair_token_coverage(dataset, chosen, rng, min_per_output=min_per_output)
    elif axis == "token":
        quotas = _allocate_quotas(size, np.ones(order), floor=min_per_output, caps=caps)
        chosen = []
        for key, quota in zip(keys, quotas, strict=True):
            bucket = grouped[key]
            lhs_values = dataset.lhs[bucket]
            bucket_weights = _skew_weights(order, skew, steepness=steepness)[lhs_values]
            probs = bucket_weights / bucket_weights.sum()
            picked = rng.choice(bucket, size=int(quota), replace=False, p=probs)
            chosen.extend(int(idx) for idx in picked)
        chosen = _repair_token_coverage(dataset, chosen, rng, min_per_output=min_per_output)
    else:
        raise ValueError(f"Unknown skew axis: {axis}")

    indices = np.sort(np.asarray(chosen, dtype=np.int64))
    sampled = dataset.subset(indices)
    certificate = spanning_certificate(sampled)
    if not certificate.full_rank:
        raise RuntimeError(
            f"full-rank sampler produced a rank-deficient subset (rank {certificate.rank}/{certificate.num_columns})"
        )
    stats = dataset_statistics(sampled)
    lhs_counts = np.bincount(sampled.lhs, minlength=order).astype(np.float64)
    lhs_probs = lhs_counts / lhs_counts.sum()
    positive = lhs_probs > 0.0
    lhs_entropy = -np.sum(lhs_probs[positive] * np.log(lhs_probs[positive]))
    sampled.metadata.update(
        {
            "composition": f"fullrank_{axis}",
            "skew": float(skew),
            "skew_axis": axis,
            "seed": seed,
            "full_rank": True,
            "certificate_rank": certificate.rank,
            "label_entropy": stats["label_entropy"],
            "lhs_entropy": float(lhs_entropy),
        }
    )
    return sampled


def _repair_token_coverage(
    dataset: GroupDataset,
    chosen: list[int],
    rng: np.random.Generator,
    min_per_output: int,
) -> list[int]:
    """Swap examples so every lhs and rhs token appears at least once.

    Extreme token skew can drop a token entirely, which silently breaks
    pair-level coverage even though the output-Fourier certificate stays full
    rank. Repairs preserve the subset size and the per-output floor.
    """
    order = dataset.group.order
    chosen_set = set(chosen)
    for attribute in ("lhs", "rhs"):
        values = getattr(dataset, attribute)
        for token in range(order):
            counts = np.bincount(values[np.asarray(sorted(chosen_set), dtype=np.int64)], minlength=order)
            if counts[token] > 0:
                continue
            candidates = np.flatnonzero((values == token))
            candidates = np.asarray([idx for idx in candidates if idx not in chosen_set], dtype=np.int64)
            if len(candidates) == 0:
                raise RuntimeError(f"cannot repair missing {attribute} token {token}: no examples available")
            selected = np.asarray(sorted(chosen_set), dtype=np.int64)
            lhs_counts = np.bincount(dataset.lhs[selected], minlength=order)
            rhs_counts = np.bincount(dataset.rhs[selected], minlength=order)
            out_counts = np.bincount(dataset.target[selected], minlength=order)
            removable = [
                int(idx)
                for idx in selected
                if lhs_counts[dataset.lhs[idx]] > 1
                and rhs_counts[dataset.rhs[idx]] > 1
                and out_counts[dataset.target[idx]] > min_per_output
            ]
            # A token-coverage repair must stay inside one output bucket.
            # Otherwise the incoming row can change the output histogram even
            # though the token-axis sampler intentionally allocated equal
            # output quotas.
            paired = []
            for outgoing in removable:
                target = dataset.target[outgoing]
                incoming_candidates = candidates[dataset.target[candidates] == target]
                if len(incoming_candidates) > 0:
                    paired.append((outgoing, incoming_candidates))
            if not paired:
                raise RuntimeError(
                    f"cannot repair missing {attribute} token {token}: "
                    "no same-output replacement"
                )
            pair_idx = int(rng.integers(len(paired)))
            outgoing, incoming_candidates = paired[pair_idx]
            incoming = int(rng.choice(incoming_candidates))
            chosen_set.remove(outgoing)
            chosen_set.add(incoming)
    return sorted(chosen_set)


def full_rank_split(
    dataset: GroupDataset,
    train_size: int,
    seed: int,
    skew: float = 0.0,
    axis: str = "output",
    steepness: float = 8.0,
    min_per_output: int = 1,
) -> tuple[GroupDataset, GroupDataset]:
    train = sample_full_rank_subset(
        dataset,
        size=train_size,
        seed=seed,
        skew=skew,
        axis=axis,
        steepness=steepness,
        min_per_output=min_per_output,
    )
    mask = np.ones(len(dataset), dtype=bool)
    mask[train.indices] = False
    test = dataset.subset(np.flatnonzero(mask))
    test.metadata.update({"split": "held_out"})
    return train, test


LEGACY_STRATEGIES = ("uniform", "front_loaded", "tail_loaded", "alternating")


def sample_composition_subset(dataset: GroupDataset, size: int, seed: int, composition) -> GroupDataset:
    """Shared composition dispatcher.

    Accepts a legacy strategy name (retained only as coverage-breaking negative
    controls), an "axis:skew" string, or a {"axis", "skew"} mapping for the
    certificate-constrained graded samplers.
    """
    if isinstance(composition, str) and composition in LEGACY_STRATEGIES:
        return sample_training_subset(dataset, size=size, seed=seed, strategy=composition)
    if isinstance(composition, dict):
        axis, skew = str(composition["axis"]), float(composition["skew"])
    else:
        axis, _, skew_text = str(composition).partition(":")
        skew = float(skew_text)
    return sample_full_rank_subset(dataset, size=size, seed=seed, skew=skew, axis=axis)


def composition_display_name(composition) -> str:
    if isinstance(composition, str) and composition in LEGACY_STRATEGIES:
        return composition
    if isinstance(composition, dict):
        return f"fullrank_{composition['axis']}_s{float(composition['skew']):g}"
    return str(composition).replace(":", "_s")


def dataset_statistics(dataset: GroupDataset) -> dict[str, float]:
    label_counts = np.bincount(dataset.target, minlength=dataset.group.order).astype(np.float64)
    label_probs = label_counts / max(label_counts.sum(), 1.0)
    positive = label_probs > 0.0
    entropy = -np.sum(label_probs[positive] * np.log(label_probs[positive]))
    pair_distances = np.sqrt((dataset.lhs - dataset.rhs) ** 2)
    return {
        "size": float(len(dataset)),
        "label_entropy": float(entropy),
        "label_balance_l2": float(np.linalg.norm(label_probs - (1.0 / dataset.group.order))),
        "geometry_spread": float(pair_distances.std()),
        "mean_abs_gap": float(np.mean(np.abs(dataset.lhs - dataset.rhs))),
    }


def held_out_split(dataset: GroupDataset, train_size: int, seed: int, strategy: str = "uniform") -> tuple[GroupDataset, GroupDataset]:
    train = sample_training_subset(dataset, size=train_size, seed=seed, strategy=strategy)
    mask = np.ones(len(dataset), dtype=bool)
    mask[train.indices] = False
    test = dataset.subset(np.flatnonzero(mask))
    test.metadata.update({"split": "held_out"})
    return train, test


def _primitive_root(p: int) -> int:
    phi = p - 1
    factors = prime_factors(phi)
    for g in range(2, p):
        if all(pow(g, phi // q, p) != 1 for q in factors):
            return g
    raise ValueError(f"No primitive root found for prime {p}")


def prime_factors(n: int) -> list[int]:
    factors = []
    candidate = 2
    current = n
    while candidate * candidate <= current:
        if current % candidate == 0:
            factors.append(candidate)
            while current % candidate == 0:
                current //= candidate
        candidate += 1
    if current > 1:
        factors.append(current)
    return factors


def _group_key_sort_key(key: str) -> tuple[str, int | str]:
    if "_" not in key:
        return key, key
    prefix, suffix = key.rsplit("_", maxsplit=1)
    if suffix.lstrip("-").isdigit():
        return prefix, int(suffix)
    return prefix, suffix
