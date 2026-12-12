"""Coverage-pinned conditioning dose-response on sparse parity.

The experiment preserves the full-rank certificate and pins coverage while
varying the conditioning of the parity design.

Design (all held fixed except the one lever):
  - Fixed full-rank Walsh certificate: all 2^k patterns present (k=3, support 0,3,7).
  - Coverage PINNED: every dose has pattern-perplexity coverage in [pin-tol, pin+tol]
    (a matched-coverage contour, verified offline to be tight, <~0.03 spread).
  - Conditioning DRAINED monotonically: lambda_min(Walsh-Gram) swept from ~0.066
    down to ~0.0022 (a ~30x range that STRADDLES the empirical grok boundary ~0.02),
    by moving mass along the pattern-count simplex while re-pinning coverage.
  - dose alpha in [0,1] indexes the ladder (0 = best conditioned, 1 = collapsed).
  - >=8 init seeds x >=2 subset seeds per dose -> onset dose-response with error bars.

Usage:
  python _parity_dose_response.py --verify           # GPU-free geometry check
  python _parity_dose_response.py --full --device cuda
"""
import argparse, json, os, time
import numpy as np

from src.parity_conditioning import parity_conditioning, support_pattern_rank
from src.parity_composition import make_test_set
from src.parity_task import ParityConfig, train_parity_on_inputs
from src.onset import detect_onset

# reuse the EXACT builders from the decisive v2 experiment so the substrate matches
from _parity_decisive_v2 import build_from_counts, pattern_coverage, _sig


def counts_from_p(p, train_size, npat):
    c = np.maximum(np.round(p * (train_size - npat) + 1).astype(np.int64), 1)
    while c.sum() > train_size:
        c[int(np.argmax(c))] -= 1
    while c.sum() < train_size:
        c[int(np.argmax(c))] += 1
    return c


def build_dose_ladder(train_size, support, n_bits, pin_cov=0.70, cov_tol=0.03,
                      n_dose=7, seed=17, n_pool=60000,
                      cond_lo=0.0020, cond_hi=0.070):
    """Find a monotone conditioning ladder at PINNED coverage.

    Search a big structured pool of count-vectors (Dirichlet at many concentrations
    + few-pattern-concentrated proposals that drive conditioning down), keep only the
    ones whose coverage sits in the pin band, then pick n_dose compositions whose
    conditioning is log-spaced across [cond_lo, cond_hi] (dense near the grok
    boundary). Every pick is full-rank (certificate preserved)."""
    rng = np.random.default_rng(seed)
    npat = 1 << len(support)
    pool = []  # (counts, cond, cov)
    for _ in range(n_pool):
        style = rng.integers(0, 3)
        if style == 0:
            a = float(np.exp(rng.uniform(np.log(0.02), np.log(12.0))))
            p = rng.dirichlet(np.full(npat, a))
        elif style == 1:  # concentrate on a subset -> lower conditioning
            m = int(rng.integers(4, npat))
            s = rng.choice(npat, m, replace=False)
            p = np.zeros(npat); p[s] = rng.dirichlet(np.full(m, rng.uniform(0.3, 4.0)))
        else:  # near-degenerate simplex corner
            p = rng.dirichlet(np.full(npat, rng.uniform(0.05, 0.5)))
        c = counts_from_p(p, train_size, npat)
        s = _sig(c, n_bits, support)
        if s is None:  # not full rank
            continue
        cond, cov = s
        if abs(cov - pin_cov) <= cov_tol and cond_lo <= cond <= cond_hi:
            pool.append((c, cond, cov))
    if len(pool) < n_dose:
        raise SystemExit(f"only {len(pool)} pinned-coverage comps found; widen cov_tol or cond range")

    # log-spaced conditioning targets (dense near the boundary), snap to nearest pool member
    targets = np.exp(np.linspace(np.log(cond_lo), np.log(cond_hi), n_dose))
    conds = np.array([pc[1] for pc in pool])
    picked, used = [], set()
    for t in targets:
        order = np.argsort(np.abs(conds - t))
        for idx in order:
            if idx not in used:
                used.add(idx); picked.append(pool[idx]); break
    picked.sort(key=lambda pc: -pc[1])  # dose 0 = best conditioned
    return picked


def verify(ladder, pin_cov):
    conds = np.array([pc[1] for pc in ladder]); covs = np.array([pc[2] for pc in ladder])
    print(f"\n{len(ladder)}-rung dose ladder (pin coverage ~{pin_cov}):")
    print(f"{'dose':>4} {'cond':>8} {'cov':>7}")
    for i, (c, cond, cov) in enumerate(ladder):
        a = i / (len(ladder) - 1)
        print(f"{a:4.2f} {cond:8.4f} {cov:7.3f}")
    print(f"\ncoverage spread (want tight): {covs.min():.3f}..{covs.max():.3f}  (range {covs.max()-covs.min():.3f})")
    print(f"conditioning spread (want wide): {conds.min():.4f}..{conds.max():.4f}  ({conds.max()/conds.min():.0f}x)")
    print(f"monotone conditioning: {'YES' if np.all(np.diff(conds) < 0) else 'NO'}")
    print(f"straddles grok boundary (~0.02): {'YES' if conds.min() < 0.02 < conds.max() else 'NO'}")


def run_train(inputs, labels, test_inputs, test_labels, cfg):
    _, hist = train_parity_on_inputs(inputs, labels, test_inputs, test_labels, cfg,
                                     early_stop_onset_threshold=0.95, early_stop_onset_window=3)
    res = detect_onset(hist.eval_steps, hist.test_acc, threshold=0.95, window=3)
    onset = res.onset_step if not res.censored else None
    return onset, (0 if res.censored else 1), res.max_step, float(np.max(hist.test_acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--n_bits", type=int, default=16)
    ap.add_argument("--train_size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--init_seeds", type=int, default=8)
    ap.add_argument("--subset_seeds", type=int, default=2)
    ap.add_argument("--n_dose", type=int, default=7)
    ap.add_argument("--support", default="0,3,7")
    ap.add_argument("--pin_cov", type=float, default=0.70)
    ap.add_argument("--cov_tol", type=float, default=0.03)
    ap.add_argument("--cond_lo", type=float, default=0.0020)
    ap.add_argument("--cond_hi", type=float, default=0.070)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/parity_dose_response/dose_response.json")
    args = ap.parse_args()

    support = tuple(int(x) for x in args.support.split(","))
    ladder = build_dose_ladder(args.train_size, support, args.n_bits,
                               pin_cov=args.pin_cov, cov_tol=args.cov_tol, n_dose=args.n_dose,
                               cond_lo=args.cond_lo, cond_hi=args.cond_hi)
    verify(ladder, args.pin_cov)
    if args.verify:
        return

    doses = []
    for i, (c, cond, cov) in enumerate(ladder):
        doses.append({"dose": i, "alpha": i / (len(ladder) - 1), "counts": c.tolist(),
                      "conditioning": float(cond), "coverage": float(cov)})

    test_ds = make_test_set(args.n_bits, support, size=1024, seed=999)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    records, done = [], set()
    if os.path.exists(args.out):
        try:
            prev = json.load(open(args.out))
            if (len(prev.get("doses", [])) == len(doses) and
                    all(abs(a["conditioning"] - b["conditioning"]) < 1e-9
                        for a, b in zip(prev["doses"], doses))):
                records = prev["records"]
                done = {(r["dose"], r["subset_seed"], r["init_seed"]) for r in records}
                print(f"resuming: {len(records)} runs done", flush=True)
        except Exception as e:
            print(f"(no usable checkpoint: {e})", flush=True)

    def save():
        json.dump({"records": records, "doses": doses, "support": list(support),
                   "n_bits": args.n_bits, "train_size": args.train_size, "steps": args.steps,
                   "init_seeds": args.init_seeds, "subset_seeds": args.subset_seeds,
                   "pin_cov": args.pin_cov}, open(args.out, "w"), indent=2)

    t0 = time.time()
    total = len(doses) * args.subset_seeds * args.init_seeds
    for d in doses:
        counts = np.array(d["counts"], dtype=np.int64)
        for ss in range(args.subset_seeds):
            # subset seed permutes WHICH rows realize the count vector (coverage &
            # conditioning are functions of counts only, so both stay pinned)
            inputs, labels = build_from_counts(counts, args.n_bits, support, seed=1000 + ss)
            for isd in range(args.init_seeds):
                if (d["dose"], ss, isd) in done:
                    continue
                cfg = ParityConfig(n_bits=args.n_bits, support=support, train_size=int(counts.sum()),
                                   test_size=1024, width=256, depth=2, lr=1e-3, weight_decay=1e-2,
                                   steps=args.steps, batch_size=0, eval_every=100, seed=isd, device=args.device)
                onset, event, maxstep, bestacc = run_train(inputs, labels, test_ds.inputs, test_ds.labels, cfg)
                records.append({"dose": d["dose"], "alpha": d["alpha"], "subset_seed": ss, "init_seed": isd,
                                "conditioning": d["conditioning"], "coverage": d["coverage"],
                                "onset": onset, "event": event, "max_step": maxstep, "best_test_acc": bestacc})
                if len(records) % 8 == 0 or len(records) == total:
                    ev = sum(r["event"] for r in records)
                    print(f"[{len(records)}/{total}] {time.time()-t0:.0f}s dose={d['dose']} "
                          f"cond={d['conditioning']:.4f} cov={d['coverage']:.3f} onset={onset} ev={event} "
                          f"| total_events={ev}", flush=True)
            save()

    save()
    # quick dose-response summary
    print("\n=== DOSE RESPONSE ===")
    print(f"{'dose':>4} {'cond':>8} {'cov':>7} {'event_rate':>11} {'median_onset':>13}")
    for d in doses:
        rr = [r for r in records if r["dose"] == d["dose"]]
        er = np.mean([r["event"] for r in rr]) if rr else float("nan")
        ons = [r["onset"] for r in rr if r["event"]]
        mo = int(np.median(ons)) if ons else None
        print(f"{d['dose']:>4} {d['conditioning']:8.4f} {d['coverage']:7.3f} {er:11.2f} {str(mo):>13}")
    print(f"\nWrote {args.out} ({len(records)} runs, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
