"""Regenerate the matched-pair teaser WITH full test-acc curves (for Figure 1).

The cached results/parity_teaser stored only onsets/events, not the curves the
teaser panel needs. This reproduces the EXACT same matched pair (find_matched
seed 123, target_cov 0.63, tol 0.06 -> the cov 0.69 vs 0.67, 29x conditioning,
0/16 vs 16/16 pair) and retrains both arms saving eval_steps + test_acc, with NO
early stop so the full memorize-then-jump trajectory is visible.
"""
import argparse, json, os
import numpy as np

from _parity_teaser import find_matched, build_from_counts
from src.parity_composition import make_test_set
from src.parity_task import ParityConfig, train_parity_on_inputs
from src.onset import detect_onset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_bits", type=int, default=16)
    ap.add_argument("--train_size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--support", default="0,3,7")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/parity_teaser/teaser_curves.json")
    args = ap.parse_args()

    support = tuple(int(x) for x in args.support.split(","))
    pair, _ = find_matched(args.n_bits, support, args.train_size, target_cov=0.63, tol=0.06, seed=123)
    test = make_test_set(args.n_bits, support, size=1024, seed=999)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    arms = []
    for label, (counts, cond, cov) in zip(["low", "high"], pair):
        print(f"arm {label}: cond={cond:.4f} cov={cov:.3f}", flush=True)
        curves, onsets, events = [], [], []
        for s in range(args.seeds):
            inp, lab = build_from_counts(counts, args.n_bits, support, seed=s)
            cfg = ParityConfig(n_bits=args.n_bits, support=support, train_size=int(counts.sum()),
                               test_size=1024, width=256, depth=2, lr=1e-3, weight_decay=1e-2,
                               steps=args.steps, batch_size=0, eval_every=100, seed=s, device=args.device)
            _, h = train_parity_on_inputs(inp, lab, test.inputs, test.labels, cfg)  # NO early stop
            r = detect_onset(h.eval_steps, h.test_acc, 0.95, 3)
            curves.append({"steps": list(h.eval_steps), "test_acc": list(h.test_acc)})
            events.append(0 if r.censored else 1)
            onsets.append(None if r.censored else r.onset_step)
            print(f"  seed {s}: event={0 if r.censored else 1} onset={None if r.censored else r.onset_step}", flush=True)
        arms.append({"label": label, "conditioning": float(cond), "coverage": float(cov),
                     "counts": counts.tolist(), "curves": curves, "onsets": onsets, "events": events,
                     "event_rate": float(np.mean(events))})
    json.dump({"arms": arms, "seeds": args.seeds, "steps": args.steps, "support": list(support)},
              open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out}")
    for a in arms:
        print(f"  {a['label']}: cov={a['coverage']:.3f} cond={a['conditioning']:.4f} "
              f"grok={sum(a['events'])}/{len(a['events'])}")


if __name__ == "__main__":
    main()
