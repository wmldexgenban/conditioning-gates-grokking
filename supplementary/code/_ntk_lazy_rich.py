"""Driver: empirical-NTK trajectories across parity compositions.

Produces the two-part lazy/rich answer:
  (1) rich is real  -> NTK drift and KTA rise over training;
  (2) the EARLY kernel schedules the rich transition -> early NTK-Excite both
      matches the training-free Walsh Excite and rank-predicts the onset step.

Checkpointed: appends one JSON line per (support, skew, seed) to results/ntk_lazy_rich/
trajectories.jsonl so an OOM/crash resumes instead of restarting.

Usage:
  python _ntk_lazy_rich.py --pilot         # 1 support x 4 skews x 2 seeds
  python _ntk_lazy_rich.py --full          # 2 supports x 9 skews x 3 seeds
"""
from __future__ import annotations

import argparse, json, os, time
import numpy as np

from src.parity_composition import sample_parity_composition, make_test_set
from src.parity_conditioning import parity_conditioning, support_pattern_rank
from src.ntk_probe import probe_ntk_trajectory
from src.onset import detect_onset

OUT_DIR = os.path.join("results", "ntk_lazy_rich")
TRAJ = os.path.join(OUT_DIR, "trajectories.jsonl")


def coverage_of(inputs, support):
    k = len(support)
    codes = inputs[:, list(support)] @ (1 << np.arange(k))
    p = np.bincount(codes, minlength=1 << k) / len(codes)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()) / (1 << k))


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    keys.add((tuple(r["support"]), r["skew"], r["seed"]))
                except Exception:
                    pass
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--train_size", type=int, default=512)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    n_bits = 16
    checkpoints = (0, 25, 50, 100, 200, 400, 800, 1600, 3000)

    if args.pilot:
        supports = [(0, 3, 7)]
        skews = [0.0, 0.2, 0.4, 0.6]
        seeds = [0, 1]
    else:
        supports = [(0, 3, 7), (1, 5, 9)]
        skews = [0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6]
        seeds = [0, 1, 2]

    already = done_keys(TRAJ)
    jobs = [(s, sk, sd) for s in supports for sk in skews for sd in seeds]
    todo = [j for j in jobs if (j[0], float(j[1]), j[2]) not in already]
    print(f"[ntk] {len(jobs)} total, {len(already)} done, {len(todo)} to run")

    t0 = time.time()
    for i, (support, skew, seed) in enumerate(todo):
        ds = sample_parity_composition(n_bits, support, args.train_size, seed=seed, skew=float(skew))
        te = make_test_set(n_bits, support, 512, seed=seed)
        cert = support_pattern_rank(ds.inputs, support)
        if not cert["full_rank"]:
            print(f"  skip non-fullrank support={support} skew={skew} seed={seed}")
            continue
        exc = parity_conditioning(ds.inputs, support)
        cov = coverage_of(ds.inputs, support)
        traj = probe_ntk_trajectory(
            ds.inputs, ds.labels, te.inputs, te.labels, support,
            train_free_excite=exc, coverage=cov, skew=float(skew), seed=seed,
            n_bits=n_bits, steps=args.steps, checkpoints=checkpoints,
        )
        steps_arr = [s.step for s in traj.snapshots]
        acc_arr = [s.test_acc for s in traj.snapshots]
        onset = detect_onset(steps_arr, acc_arr, threshold=0.95, window=1)
        rec = traj.to_dict()
        rec["onset_step"] = onset.onset_step
        rec["censored"] = onset.censored
        with open(TRAJ, "a") as f:
            f.write(json.dumps(rec) + "\n")
        el = time.time() - t0
        eta = el / (i + 1) * (len(todo) - i - 1)
        print(f"  [{i+1}/{len(todo)}] sup={support} skew={skew:.2f} seed={seed} "
              f"exc={exc:.4f} cov={cov:.3f} onset={onset.onset_step} "
              f"drift0->end={traj.snapshots[0].ntk_drift:.1f}->{traj.snapshots[-1].ntk_drift:.1f} "
              f"| {el:.0f}s ETA {eta:.0f}s")
    print(f"[ntk] done in {time.time()-t0:.0f}s -> {TRAJ}")


if __name__ == "__main__":
    main()
