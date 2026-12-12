from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from src.stats_utils import censored_rank_score, spearman_rank


def margin_decomposition(logo_payload: dict[str, Any]) -> dict[str, Any]:
    records = logo_payload["records"]
    target = np.asarray(
        [
            record.get("criticality_rmst", record.get("delta_duration", record.get("delta_onset", 0.0)))
            for record in records
        ],
        dtype=np.float64,
    )
    has_group_rmst = all("criticality_rmst" in record for record in records)
    durations = np.asarray(
        [
            record["criticality_rmst"]
            if has_group_rmst
            else record.get("duration", record.get("delta_onset", 0.0))
            for record in records
        ],
        dtype=np.float64,
    )
    events = np.ones(len(records), dtype=np.int64) if has_group_rmst else np.asarray(
        [record.get("event", 0 if record.get("censored", False) else 1) for record in records],
        dtype=np.int64,
    )
    total = np.asarray([record["delta_g"] for record in records], dtype=np.float64)
    power = np.asarray([record["delta_power"] for record in records], dtype=np.float64)
    components = {
        "conditioning": np.asarray([record["conditioning_contribution"] for record in records], dtype=np.float64),
        "coverage": np.asarray([record["coverage_contribution"] for record in records], dtype=np.float64),
        "pair": np.asarray([record.get("pair_contribution", 0.0) for record in records], dtype=np.float64),
        "capacity": np.asarray([record["capacity_contribution"] for record in records], dtype=np.float64),
    }
    if np.all(events == 1):
        metric_name = "spearman"
        metric = lambda values: spearman_rank(values, target)
        comparable_pairs = int(len(events) * (len(events) - 1) // 2)
    else:
        metric_name = "censor_adjusted_somers_d"
        metric = lambda values: float(censored_rank_score(values, durations, events)["score"])
        comparable_pairs = int(censored_rank_score(total, durations, events)["comparable_pairs"])
    rank_total = metric(total)
    rank_power = metric(power)
    shapley = _shapley_rank_contributions(components, metric)
    baseline_offset = -rank_power
    return {
        "rank_metric": metric_name,
        "comparable_pairs": comparable_pairs,
        "rank_total": rank_total,
        "rank_power": rank_power,
        "rank_conditioning": metric(components["conditioning"]),
        "rank_coverage": metric(components["coverage"]),
        "rank_pair": metric(components["pair"]),
        "rank_capacity": metric(components["capacity"]),
        "conditioning_margin_contribution": shapley["conditioning"],
        "coverage_margin_contribution": shapley["coverage"],
        "pair_margin_contribution": shapley["pair"],
        "capacity_margin_contribution": shapley["capacity"],
        "power_baseline_offset": baseline_offset,
        "total_margin": float(rank_total - rank_power),
        "decomposition_sum": float(sum(shapley.values()) + baseline_offset),
    }


def _shapley_rank_contributions(
    components: dict[str, np.ndarray],
    metric,
) -> dict[str, float]:
    names = list(components)
    contributions = {name: 0.0 for name in names}
    permutations = list(itertools.permutations(names))
    for permutation in permutations:
        running = np.zeros_like(next(iter(components.values())), dtype=np.float64)
        previous_score = 0.0
        for name in permutation:
            running = running + components[name]
            score = metric(running)
            contributions[name] += score - previous_score
            previous_score = score
    return {name: float(value / len(permutations)) for name, value in contributions.items()}
