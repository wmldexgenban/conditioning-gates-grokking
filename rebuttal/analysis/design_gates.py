"""Freeze previously reported gates before training any new compositions."""
from __future__ import annotations

import hashlib
import argparse
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BITS = (np.arange(16)[:, None] >> np.arange(4)) & 1


def design(pairs):
    phi = np.stack([BITS[:, a] & BITS[:, b] for a, b in pairs], axis=1)
    signs = 1 - 2 * phi
    w = np.stack([np.prod(signs[:, list(c)], axis=1)
                  for r in (1, 2, 3) for c in combinations(range(3), r)], axis=1) / np.sqrt(7)
    return phi, w


def integer_counts(p):
    c = 1 + np.floor(p * 752).astype(np.int64)
    c[np.arange(len(c)), np.argmax(p, axis=1)] += 768 - c.sum(axis=1)
    return c


def make_pool(seed, phi, n=60000):
    rng = np.random.default_rng(seed)
    alpha = np.exp(rng.uniform(np.log(.03), np.log(12), n))
    p = rng.gamma(alpha[:, None], 1, (n, 16))
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-300)
    first = integer_counts(p)
    same = np.flatnonzero(phi[:, 0] == phi[:, 1])
    other = np.flatnonzero(phi[:, 0] != phi[:, 1])
    p = np.zeros((n, 16))
    a, b = rng.gamma(5, 1, (n, len(same))), rng.gamma(2, 1, (n, len(other)))
    leak = rng.uniform(.001, .38, (n, 1))
    p[:, same] = a / a.sum(axis=1, keepdims=True) * (1 - leak)
    p[:, other] = b / b.sum(axis=1, keepdims=True) * leak
    second = integer_counts(p)
    p = np.zeros((n // 3, 16))
    for i in range(len(p)):
        chosen = rng.choice(16, rng.integers(7, 12), replace=False)
        p[i, chosen] = rng.dirichlet(np.full(len(chosen), rng.uniform(4, 30)))
    return np.unique(np.vstack([first, second, integer_counts(p)]), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, choices=(1, 2), default=1)
    args = ap.parse_args()
    configs = {"chain": {"pairs": [(0, 1), (1, 2), (2, 3)], "threshold": .005,
                         "steps": 12000, "weight_decay": .01, "seed": 202610261},
               "star": {"pairs": [(0, 1), (0, 2), (0, 3)], "threshold": .015,
                        "steps": 20000, "weight_decay": .1, "seed": 202610262}}
    groups = []
    for task, cfg in configs.items():
        phi, w = design(cfg["pairs"])
        counts = make_pool(cfg["seed"], phi)
        p = counts / 768
        cov = np.exp(-(p * np.log(p)).sum(axis=1)) / 16
        cond = np.linalg.eigvalsh(np.einsum("bi,ij,ik->bjk", p, w, w))[:, 0] + 1e-8
        frozen_path = "capstone_v3/capstone_v3.json" if task == "chain" else "capstone_task2/capstone_task2.json"
        old = json.loads((ROOT / "results" / frozen_path).read_text())
        used = {tuple(c["counts"]) for c in old["compositions"]}
        # 12 primary, above the published coverage gate; 4 below-gate controls.
        cells = [("primary", cv, side, rep) for cv in ((.725, .80), (.80, .89))
                 for side in ("below", "above") for rep in range(3)]
        cells += [("below_coverage_control", (.56, .715), side, rep)
                  for side in ("below", "above") for rep in range(2)]
        threshold = cfg["threshold"]
        if args.version == 2:
            event_cids = {r["cid"] for r in old["records"] if r["event"]}
            core = [c for c in old["compositions"] if c["coverage"] >= .72]
            gap = [max(c["conditioning"] for c in core if c["cid"] not in event_cids),
                   min(c["conditioning"] for c in core if c["cid"] in event_cids)]
            if gap[0] >= gap[1]:
                raise ValueError("Development bank has no separating interval")
            threshold = float(np.mean(gap))
        for role, (clo, chi), side, rep in cells:
            if args.version == 2:
                ratio = {"below": [.70, .88, .98], "above": [1.02, 1.12, 1.45]}[side][rep]
                rlo, rhi = ratio - .008, ratio + .008
            else:
                rlo, rhi = (.65, .92) if side == "below" else (1.08, 1.8)
            mask = ((cov >= clo) & (cov < chi) & (cond >= rlo * threshold)
                    & (cond <= rhi * threshold))
            candidates = np.flatnonzero(mask)
            target_cond = threshold * ((rlo + rhi) / 2 if args.version == 2 else
                                       (rlo + (rep + 1) / 4 * (rhi - rlo)))
            target_cov = (clo + chi) / 2
            distance = ((cov[candidates] - target_cov) / (chi - clo)) ** 2
            distance += (np.log(cond[candidates] / target_cond)) ** 2
            pick = None
            for i in candidates[np.argsort(distance)]:
                if tuple(counts[i]) not in used:
                    pick = int(i)
                    break
            if pick is None:
                raise ValueError(f"No candidates: {task} {role} {side} {clo, chi}")
            used.add(tuple(counts[pick]))
            groups.append({"cid": len(groups), "task": task, "role": role,
                           "spectral_side": side, "counts": counts[pick].tolist(),
                           "conditioning": float(cond[pick]), "coverage": float(cov[pick]),
                           "rank": int(np.linalg.matrix_rank(w)), "patterns_present": 16,
                           "conditioning_threshold": threshold, "coverage_threshold": .72,
                           "threshold_ratio": float(cond[pick] / threshold),
                           "development_gap": gap if args.version == 2 else None,
                           "paper_rounded_threshold": cfg["threshold"],
                           "predicted_any_seed_event": side == "above" if role == "primary" else None,
                           "steps": cfg["steps"], "weight_decay": cfg["weight_decay"]})
        print(task, "pool", len(counts), "groups", sum(g["task"] == task for g in groups), flush=True)
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "protocol_version": args.version,
                "pre_training_revision": ("v2 audit: exact development-gap midpoint instead of rounded text cutoff; "
                                          "include 0.98/1.02 near-boundary points; no new outcomes read"
                                          if args.version == 2 else None),
                "stage": "frozen_geometry_before_new_training_outcomes",
                "selection_uses": "only geometry; original reported gate values and configurations",
                "primary_endpoint": "any onset in 8 seeds per above-coverage composition; report all event rates",
                "secondary_endpoints": ["seed_event_rate", "RMST_own_task_budget", "ordering_above_coverage"],
                "normalization": "7 product-character columns each divided by sqrt(7); trace Gram=1",
                "task_designs": groups, "init_seeds": list(range(8)),
                "training": {"n_bits": 20, "train_size": 768, "test_size": 2048,
                             "width": 256, "depth": 2, "lr": .001, "eval_every": 200,
                             "onset_threshold": .95, "onset_window": 3},
                "compute_policy": "bounded shared GPU; one seed-batch process at a time for E3; admission free>=2300MiB; CUDA fraction .10; process exits after each composition"}
    protocol["protocol_sha256_before_this_field"] = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    path = ROOT / ("rebuttal/results/gates_design_geometry_v2.json" if args.version == 2 else
                   "rebuttal/results/gates_design_geometry.json")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen design {path}")
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("FROZEN", path, "planned runs", len(groups) * 8, flush=True)


if __name__ == "__main__":
    main()
