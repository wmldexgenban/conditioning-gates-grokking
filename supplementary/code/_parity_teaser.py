"""Teaser and matched-pair survival on the decoupled parity substrate.

The old teaser/matched-pair lived on the group token axis (declared inert) and
rested on a 1-in-4 censored-seed difference. Here we rebuild them where coverage
and conditioning genuinely decouple: two parity compositions with MATCHED coverage
but very different Walsh conditioning, each trained at many seeds, so the survival
curves separate on conditioning at fixed coverage.

We reuse the exact composition builder from the decisive experiment and select:
  - a matched-coverage PAIR (cov ~equal, conditioning ~5x apart), and
  - a graded LADDER of 4 compositions spanning the transition at ~fixed coverage,
each trained at --seeds init seeds (default 16).
"""
import argparse, json, os, time
import numpy as np

from _parity_decisive import build_from_counts, pattern_coverage, make_count_vectors, _counts_signature
from src.parity_conditioning import parity_conditioning, support_pattern_rank
from src.parity_composition import make_test_set
from src.parity_task import ParityConfig, train_parity_on_inputs
from src.onset import detect_onset


def find_matched(n_bits, support, train_size, target_cov=0.63, tol=0.06, seed=123):
    """Search count-vectors for a matched-coverage pair (low vs high conditioning)
    and a 4-rung ladder near target_cov."""
    npat = 1 << len(support)
    rng = np.random.default_rng(seed)
    cands = []
    for _ in range(4000):
        alpha = float(np.exp(rng.uniform(np.log(0.1), np.log(6.0))))
        p = rng.dirichlet(np.full(npat, alpha))
        c = np.maximum(np.round(p * (train_size - npat)).astype(np.int64) + 1, 1)
        while c.sum() > train_size: c[int(np.argmax(c))] -= 1
        while c.sum() < train_size: c[int(np.argmax(c))] += 1
        cond, cov = _counts_signature(c, n_bits, support)
        cert = support_pattern_rank(build_from_counts(c, n_bits, support, 0)[0], support)
        if cert["full_rank"] and abs(cov - target_cov) < tol:
            cands.append((c, cond, cov))
    cands.sort(key=lambda x: x[1])
    if len(cands) < 4:
        raise SystemExit(f"only {len(cands)} matched-coverage candidates; widen tol")
    # pair: lowest vs highest conditioning within the band
    pair = [cands[0], cands[-1]]
    # ladder: 4 evenly spaced by conditioning rank
    idx = np.linspace(0, len(cands) - 1, 4).round().astype(int)
    ladder = [cands[i] for i in idx]
    return pair, ladder


def run(counts, n_bits, support, test, seeds, steps, device):
    durations, events = [], []
    onsets = []
    for s in range(seeds):
        inp, lab = build_from_counts(counts, n_bits, support, seed=s)
        cfg = ParityConfig(n_bits=n_bits, support=support, train_size=int(counts.sum()),
                           test_size=len(test.labels), width=256, depth=2, lr=1e-3, weight_decay=1e-2,
                           steps=steps, batch_size=0, eval_every=100, seed=s, device=device)
        _, h = train_parity_on_inputs(inp, lab, test.inputs, test.labels, cfg,
                                      early_stop_onset_threshold=0.95, early_stop_onset_window=3)
        r = detect_onset(h.eval_steps, h.test_acc, 0.95, 3)
        if r.censored:
            durations.append(r.max_step); events.append(0)
        else:
            durations.append(r.onset_step); events.append(1); onsets.append(r.onset_step)
    return durations, events, onsets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_bits", type=int, default=16)
    ap.add_argument("--train_size", type=int, default=512)
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--target_cov", type=float, default=0.63)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/parity_teaser/parity_teaser.json")
    args = ap.parse_args()
    support = (0, 3, 7)
    test = make_test_set(args.n_bits, support, 2048, 999)
    pair, ladder = find_matched(args.n_bits, support, args.train_size, args.target_cov)
    print("PAIR:")
    for c, cond, cov in pair: print(f"  cond={cond:.4f} cov={cov:.3f}")
    print("LADDER:")
    for c, cond, cov in ladder: print(f"  cond={cond:.4f} cov={cov:.3f}")

    out = {"pair": [], "ladder": [], "seeds": args.seeds, "target_cov": args.target_cov,
           "n_bits": args.n_bits, "train_size": args.train_size, "steps": args.steps, "support": support}
    t0 = time.time()
    for tag, group in (("pair", pair), ("ladder", ladder)):
        for c, cond, cov in group:
            dur, ev, ons = run(np.array(c), args.n_bits, support, test, args.seeds, args.steps, args.device)
            out[tag].append({"conditioning": float(cond), "coverage": float(cov),
                             "durations": dur, "events": ev, "onsets": ons,
                             "event_rate": float(np.mean(ev)),
                             "median_onset": float(np.median(ons)) if ons else None})
            print(f"[{tag}] cond={cond:.4f} cov={cov:.3f} grok={sum(ev)}/{len(ev)} "
                  f"median_onset={np.median(ons) if ons else None} ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
