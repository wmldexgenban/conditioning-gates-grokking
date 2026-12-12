"""Outcome-blind geometry search for the rebuttal's new controlled experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "rebuttal" / "results"
MASKS = [sum(1 << j for j in c) for r in (1, 2, 3) for c in combinations(range(3), r)]
BITS = (np.arange(8)[:, None] >> np.arange(3)) & 1
W = np.stack([(-1.0) ** np.sum(BITS[:, [j for j in range(3) if m & (1 << j)]], axis=1)
              for m in MASKS], axis=1) / np.sqrt(7.0)
Y = (-1.0) ** BITS.sum(axis=1)


def signatures(counts: np.ndarray) -> dict[str, np.ndarray]:
    p = counts / counts.sum(axis=1, keepdims=True)
    gram = np.einsum("bi,ij,ik->bjk", p, W, W)
    values = np.linalg.eigvalsh(gram)
    ordered = np.sort(counts, axis=1)
    return {"conditioning": values[:, 0] + 1e-8,
            "coverage": np.exp(-(p * np.log(np.maximum(p, 1e-300))).sum(axis=1)) / 8,
            "label_balance": np.abs(p @ Y) / 2,
            "min_count": ordered[:, 0], "second_count": ordered[:, 1],
            "two_tail_mass": ordered[:, :2].sum(axis=1) / 512}


def old_count_keys() -> set[tuple[int, ...]]:
    keys = set()
    for rel in ["decisive_parity/parity_decisive.json",
                "decisive_parity_v2/parity_decisive_v2.json",
                "decisive_parity_v2/parity_decisive_dense.json",
                "parity_dose_response/dose_response_merged.json"]:
        data = json.loads((ROOT / "results" / rel).read_text(encoding="utf-8"))
        for c in data.get("compositions", data.get("doses", [])):
            keys.add(tuple(c["counts"]))
    return keys


def make_pool(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    alpha = np.exp(rng.uniform(np.log(.03), np.log(8), n))
    raw = rng.gamma(alpha[:, None], 1, (n, 8))
    p = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-300)
    counts = 1 + np.floor(p * 504).astype(np.int64)
    counts[np.arange(n), np.argmax(p, axis=1)] += 512 - counts.sum(axis=1)
    return np.unique(counts, axis=0)


def select_pairs(counts: np.ndarray, features: dict[str, np.ndarray],
                 exact_second: bool, n_pairs: int) -> list[dict]:
    cond, cov, bal = [features[k] for k in ("conditioning", "coverage", "label_balance")]
    forbidden = old_count_keys()
    candidates = []
    # These conditions use only geometry and previously published operating bounds.
    low = (cond >= .010) & (cond <= .0255) & (cov >= .55) & (cov <= .90)
    high = (cond >= .0275) & (cond <= .075) & (cov >= .55) & (cov <= .90)
    group_keys = np.c_[features["min_count"], features["second_count"]] if exact_second else features["min_count"][:, None]
    for key in np.unique(group_keys[low], axis=0):
        group = np.all(group_keys == key, axis=1)
        li, hi = np.flatnonzero(low & group), np.flatnonzero(high & group)
        if not len(li) or not len(hi):
            continue
        tree = cKDTree(np.c_[cov[hi] / .0075, bal[hi] / .01])
        distances, near = tree.query(np.c_[cov[li] / .0075, bal[li] / .01], k=min(12, len(hi)))
        if near.ndim == 1:
            near, distances = near[:, None], distances[:, None]
        for row, a in enumerate(li):
            if tuple(counts[a]) in forbidden:
                continue
            for col, local in enumerate(near[row]):
                b = hi[local]
                ratio = cond[b] / cond[a]
                if (abs(cov[a] - cov[b]) <= .0075 and abs(bal[a] - bal[b]) <= .01
                        and ratio >= (1.20 if exact_second else 1.6)
                        and tuple(counts[b]) not in forbidden):
                    candidates.append((float(distances[row, col]), -float(ratio), int(a), int(b)))
    candidates.sort()
    used, selected = set(), []
    for distance, neg_ratio, a, b in candidates:
        if a in used or b in used:
            continue
        def arm(i: int) -> dict:
            return {"counts": counts[i].tolist(), **{k: float(v[i]) for k, v in features.items()}}
        selected.append({"pair": len(selected), "low": arm(a), "high": arm(b),
                         "conditioning_ratio": -neg_ratio, "matching_distance": distance})
        used.update((a, b))
        if len(selected) == n_pairs:
            break
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-size", type=int, default=180000)
    ap.add_argument("--seed", type=int, default=20261025)
    ap.add_argument("--pairs", type=int, default=8)
    args = ap.parse_args()
    counts = make_pool(args.pool_size, args.seed)
    f = signatures(counts)
    simple = select_pairs(counts, f, False, args.pairs)
    strict = select_pairs(counts, f, True, args.pairs)
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "geometry_only_no_new_training_outcomes_read",
        "pool_seed": args.seed, "pool_size_requested": args.pool_size,
        "unique_count_vectors": len(counts),
        "normalization": "W=all_7_nonempty_Walsh/sqrt(7);G=W.T@diag(counts/N)@W",
        "invariants": {"train_size": 512, "support": [0, 3, 7], "all_patterns_present": True,
                       "coverage_gap_max": .0075, "label_balance_gap_max": .01},
        "selection_uses": "only counts and analytic spectrum; excludes prior exact count vectors",
        "minimum_count_matched_pairs": simple,
        "two_smallest_counts_exactly_matched_pairs": strict,
        "training_plan": {"init_seeds": list(range(8)), "steps": 15000, "eval_every": 100,
                          "width": 256, "depth": 2, "lr": .001, "weight_decay": .01,
                          "test_size": 1024, "onset_threshold": .95, "onset_window": 3,
                          "primary_units": "disjoint composition pairs",
                          "primary_outcomes": ["paired_event_rate_difference", "paired_RMST_difference"]}}
    digest_payload = json.dumps(protocol, sort_keys=True, ensure_ascii=True).encode()
    protocol["protocol_sha256_before_this_field"] = hashlib.sha256(digest_payload).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "paired_design_geometry.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite a frozen design: {path}")
    path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"file": str(path), "pool": len(counts), "min_matched": len(simple),
                      "two_tail_matched": len(strict),
                      "min_ratio": min((p["conditioning_ratio"] for p in simple), default=None),
                      "strict_min_ratio": min((p["conditioning_ratio"] for p in strict), default=None)}, indent=2))


if __name__ == "__main__":
    main()
