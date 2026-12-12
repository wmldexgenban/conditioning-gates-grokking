"""Robustness sweep: does the conditioning->grokking relationship
survive across width, depth, learning rate, and weight decay?

We take a fixed ladder of parity compositions spanning the conditioning transition
(coverage roughly controlled) and, for each architecture/optimizer setting, measure
whether conditioning still predicts grok onset (Spearman conditioning->onset, and
grok event rate ordered by conditioning). If the sign/ordering survives every
setting, the mechanism is not an artifact of one operating point.
"""
import argparse, json, os, time
import numpy as np

from _parity_decisive import build_from_counts, pattern_coverage, _counts_signature
from src.parity_conditioning import parity_conditioning, support_pattern_rank
from src.parity_composition import make_test_set
from src.parity_task import ParityConfig, train_parity_on_inputs
from src.onset import detect_onset
from scipy.stats import spearmanr


def make_ladder(n_bits, support, train_size, n_rungs=8, seed=7):
    """Compositions spanning conditioning from collapse to well-conditioned."""
    npat = 1 << len(support)
    rng = np.random.default_rng(seed)
    cands = []
    for _ in range(3000):
        alpha = float(np.exp(rng.uniform(np.log(0.1), np.log(6.0))))
        p = rng.dirichlet(np.full(npat, alpha))
        c = np.maximum(np.round(p * (train_size - npat)).astype(np.int64) + 1, 1)
        while c.sum() > train_size: c[int(np.argmax(c))] -= 1
        while c.sum() < train_size: c[int(np.argmax(c))] += 1
        cond, cov = _counts_signature(c, n_bits, support)
        if support_pattern_rank(build_from_counts(c, n_bits, support, 0)[0], support)["full_rank"]:
            cands.append((c, cond, cov))
    cands.sort(key=lambda x: x[1])
    idx = np.linspace(0, len(cands) - 1, n_rungs).round().astype(int)
    return [cands[i] for i in idx]


def eval_setting(ladder, n_bits, support, test, seeds, steps, device, **cfgkw):
    rows = []
    for c, cond, cov in ladder:
        ons, evs = [], []
        for s in range(seeds):
            inp, lab = build_from_counts(np.array(c), n_bits, support, seed=s)
            cfg = ParityConfig(n_bits=n_bits, support=support, train_size=int(np.sum(c)),
                               test_size=len(test.labels), steps=steps, batch_size=0,
                               eval_every=100, seed=s, device=device, **cfgkw)
            _, h = train_parity_on_inputs(inp, lab, test.inputs, test.labels, cfg,
                                          early_stop_onset_threshold=0.95, early_stop_onset_window=3)
            r = detect_onset(h.eval_steps, h.test_acc, 0.95, 3)
            ons.append(r.onset_step if not r.censored else r.max_step)
            evs.append(0 if r.censored else 1)
        rows.append({"conditioning": cond, "coverage": cov,
                     "mean_onset": float(np.mean(ons)), "event_rate": float(np.mean(evs))})
    conds = np.array([r["conditioning"] for r in rows])
    onsets = np.array([r["mean_onset"] for r in rows])
    rho = spearmanr(conds, onsets).statistic
    return rows, float(rho)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_bits", type=int, default=16)
    ap.add_argument("--train_size", type=int, default=512)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/robustness/robustness.json")
    args = ap.parse_args()
    support = (0, 3, 7)
    test = make_test_set(args.n_bits, support, 2048, 999)
    ladder = make_ladder(args.n_bits, support, args.train_size)
    print("ladder conditioning:", [f"{c[1]:.4f}" for c in ladder], flush=True)

    # settings: vary one axis at a time around the base (width=256,depth=2,lr=1e-3,wd=1e-2)
    settings = [
        ("base",        dict(width=256, depth=2, lr=1e-3, weight_decay=1e-2)),
        ("width_64",    dict(width=64,  depth=2, lr=1e-3, weight_decay=1e-2)),
        ("width_512",   dict(width=512, depth=2, lr=1e-3, weight_decay=1e-2)),
        ("depth_1",     dict(width=256, depth=1, lr=1e-3, weight_decay=1e-2)),
        ("depth_3",     dict(width=256, depth=3, lr=1e-3, weight_decay=1e-2)),
        ("lr_3e-4",     dict(width=256, depth=2, lr=3e-4, weight_decay=1e-2)),
        ("lr_3e-3",     dict(width=256, depth=2, lr=3e-3, weight_decay=1e-2)),
        ("wd_1e-3",     dict(width=256, depth=2, lr=1e-3, weight_decay=1e-3)),
        ("wd_1e-1",     dict(width=256, depth=2, lr=1e-3, weight_decay=1e-1)),
    ]
    out = {"ladder_conditioning": [c[1] for c in ladder], "settings": {}}
    t0 = time.time()
    for name, kw in settings:
        rows, rho = eval_setting(ladder, args.n_bits, support, test, args.seeds, args.steps, args.device, **kw)
        out["settings"][name] = {"config": kw, "rows": rows, "spearman_cond_onset": rho}
        ers = " ".join(f"{r['event_rate']:.1f}" for r in rows)
        print(f"[{name}] Spearman(cond,onset)={rho:+.3f}  event_rates=[{ers}]  ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    rhos = [v["spearman_cond_onset"] for v in out["settings"].values()]
    print(f"\n=== all Spearman(cond,onset): min={min(rhos):+.3f} max={max(rhos):+.3f} ===")
    print(f"conditioning->onset relationship {'SURVIVES all settings' if max(rhos) < -0.3 else 'FRAGILE'}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
