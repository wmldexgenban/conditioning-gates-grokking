"""Decoupled sampler for the non-orthogonal conjunction task.

The sampler draws the 16-config marginal
from Dirichlet(alpha). That proposal ties coverage (entropy of the marginal) to
conditioning (min-eig of the conjunction-product Gram): high alpha => near-uniform
marginal => simultaneously high coverage AND well-conditioned. The visited region was
an L-shape; every high-coverage composition sat above the grok boundary, so coverage
carried the partial-correlation leverage by default and conditioning looked weak.

The coupling is a property of the proposal, not the task. Coverage is a symmetric
functional of the marginal (entropy, relabel-invariant); conditioning is asymmetric
(depends on WHICH configs carry mass, via conjunction-feature collinearity). Their
level sets differ, so a structured search moves one while holding the other. The
region map (_capstone_region_map.py) confirms the decisive corner exists: coverage
0.74 with conditioning 0.0004 (below the grok boundary) IS reachable by loading mass
on the 12 configs where phi1==phi2 (features collinear) while keeping entropy high.

This sampler unions three proposals (Dirichlet + low-cond/high-cov hunt +
high-cond/low-cov hunt), restricts to the coverage core [0.55, 0.88] where the two
predictors genuinely decouple (35-54x conditioning spread at matched coverage,
straddling the ~0.006 grok boundary), and stratifies matched-coverage / opposite-
conditioning cells. Full coverage (>0.93) is EXCLUDED from the core design because a
near-uniform marginal forces high conditioning on this task -- a structural fact, not
an analysis choice -- but a few full-coverage anchors are kept and reported separately.

Usage: python _capstone_v3.py --verify        # GPU-free geometry check
       python _capstone_v3.py --seeds 8 --device cuda
"""
import argparse, json, os, time
from itertools import combinations
import numpy as np
from scipy.stats import rankdata, spearmanr

from src.composition_task import (build_from_config_counts, make_test_set,
                                   composition_conditioning, config_coverage, config_rank,
                                   conj_design_matrix, CONJ_PAIRS, SIGNAL_BITS)
from src.parity_task import ParityConfig, train_parity_on_inputs
from src.onset import detect_onset

N_BITS = 20
TRAIN = 768
GROK_BOUNDARY = 0.006  # empirical: conditioning below this censors within budget


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]; be, *_ = np.linalg.lstsq(b1, a, rcond=None); return a - b1 @ be
    ex, ey = resid(rx, rz), resid(ry, rz)
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12: return 0.0
    return float(np.corrcoef(ex, ey)[0, 1])


def config_bits(code):
    return np.array([(code >> j) & 1 for j in range(4)], dtype=np.int64)


PHI = np.stack([np.array([config_bits(code)[a] & config_bits(code)[c]
                          for a, c in CONJ_PAIRS]) for code in range(16)], axis=0)
_phi_pm = 1.0 - 2.0 * PHI
_COLS = []
for _r in range(1, 4):
    for _combo in combinations(range(3), _r):
        _COLS.append(np.prod(_phi_pm[:, list(_combo)], axis=1))
_M16 = np.stack(_COLS, axis=1) / np.sqrt(7)  # (16,7) product-feature design per config


def cond_cov_fast(counts):
    counts = np.asarray(counts, dtype=np.float64)
    p = counts / counts.sum()
    pos = p > 0
    ent = -np.sum(p[pos] * np.log(p[pos]))
    cov = float(np.exp(ent) / 16)
    gram = (_M16 * p[:, None]).T @ _M16
    cond = float(np.linalg.eigvalsh(gram).min() + 1e-8)
    rank = int(np.linalg.matrix_rank(_M16[pos]))
    return cond, cov, rank


def counts_from_p(p, train=TRAIN):
    c = np.maximum(np.round(p * (train - 16)).astype(np.int64), 0)
    c[(p > 1e-9) & (c < 1)] = 1
    while c.sum() > train: c[int(np.argmax(c))] -= 1
    while c.sum() < train: c[int(np.argmax(np.where(c > 0, p, -1.0)))] += 1
    return c


def build_pool(seed=7, n_each=6000):
    rng = np.random.default_rng(seed)
    collinear = [code for code in range(16) if PHI[code, 0] == PHI[code, 1]]
    others = [c for c in range(16) if c not in collinear]
    pool = []

    def add(c):
        cond, cov, rank = cond_cov_fast(c)
        if rank == 7:
            pool.append((c.astype(np.int64), cond, cov))

    # 1) Dirichlet baseline (covers the diagonal + full-coverage anchors)
    for _ in range(n_each):
        a = float(np.exp(rng.uniform(np.log(0.05), np.log(12.0))))
        add(counts_from_p(rng.dirichlet(np.full(16, a))))
    # 2) low-cond / high-cov hunt (the corner Dirichlet missed)
    for _ in range(n_each):
        p = np.zeros(16)
        base = rng.dirichlet(np.full(len(collinear), rng.uniform(2.0, 20.0)))
        p[collinear] = base * (1.0 - rng.uniform(0.0, 0.35))
        leak = rng.uniform(0.0, 0.35)
        if leak > 1e-6:
            p[others] = rng.dirichlet(np.full(len(others), rng.uniform(0.5, 8.0))) * leak
        add(counts_from_p(p / p.sum()))
    # 3) high-cond / low-cov hunt (few well-chosen configs)
    for _ in range(n_each):
        k = int(rng.integers(7, 11))
        subset = rng.choice(16, size=k, replace=False)
        p = np.zeros(16); p[subset] = rng.dirichlet(np.full(k, rng.uniform(4.0, 40.0)))
        add(counts_from_p(p))
    return pool


def make_configs(seed=7, cov_bins=(0.55, 0.66, 0.77, 0.88), per_bin=9, n_anchor_full=3):
    """Matched-coverage / opposite-conditioning cells over the DECOUPLED region.
    Within each coverage bin, pick per_bin comps spanning the full in-bin conditioning
    range (so each bin straddles the grok boundary), deduping near-identical points."""
    pool = build_pool(seed)
    picked = []
    for lo, hi in zip(cov_bins[:-1], cov_bins[1:]):
        cell = [pc for pc in pool if lo <= pc[2] < hi]
        if len(cell) < per_bin:
            continue
        cell.sort(key=lambda pc: pc[1])
        # log-spaced indices to sample the conditioning range densely near the boundary
        idx = np.unique(np.round(np.linspace(0, len(cell) - 1, per_bin)).astype(int))
        for i in idx:
            picked.append(cell[i])
    # a few full-coverage anchors (reported separately; structurally high-cond)
    full = [pc for pc in pool if pc[2] >= 0.93]
    if full:
        full.sort(key=lambda pc: -pc[2])
        for i in np.unique(np.round(np.linspace(0, len(full) - 1, n_anchor_full)).astype(int)):
            picked.append(full[i])
    # dedup
    seen, out = set(), []
    for c, cond, cov in picked:
        k = (round(cond, 5), round(cov, 4))
        if k in seen: continue
        seen.add(k); out.append((c, cond, cov))
    out.sort(key=lambda pc: (pc[2], pc[1]))
    return out


def verify(comps):
    cond = np.array([c[1] for c in comps]); cov = np.array([c[2] for c in comps])
    print(f"\n{len(comps)} comps; cond[{cond.min():.4f},{cond.max():.4f}] cov[{cov.min():.3f},{cov.max():.3f}]")
    print(f"collinearity Spearman(cond,cov) = {spearmanr(cond,cov).statistic:+.3f}  (want |.|<0.5)")
    core = [c for c in comps if c[2] < 0.90]
    ccond = np.array([c[1] for c in core]); ccov = np.array([c[2] for c in core])
    print(f"core (cov<0.90): n={len(core)} collinearity={spearmanr(ccond,ccov).statistic:+.3f}")
    print("\nmatched-coverage conditioning spread + boundary straddle per bin:")
    for lo, hi in [(0.55,0.66),(0.66,0.77),(0.77,0.88),(0.90,1.001)]:
        m = (cov >= lo) & (cov < hi)
        if m.sum() < 2:
            print(f"  cov[{lo:.2f},{hi:.2f}]: n={m.sum()}"); continue
        cm = cond[m]
        below = int((cm < GROK_BOUNDARY).sum()); above = int((cm >= GROK_BOUNDARY).sum())
        print(f"  cov[{lo:.2f},{hi:.2f}]: n={m.sum():2d} cond[{cm.min():.4f},{cm.max():.4f}] "
              f"spread={cm.max()/max(cm.min(),1e-9):3.0f}x  straddle: {below} below / {above} above boundary")
    print("\nDECISIVE: at matched coverage, do we have grok-boundary-straddling conditioning contrast?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/capstone_v3/capstone_v3.json")
    args = ap.parse_args()

    comps = make_configs()
    if args.verify:
        verify(comps); return

    verify(comps)
    test = make_test_set(N_BITS, 2048, 999)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    comp_meta = [{"cid": i, "counts": c.tolist(), "conditioning": float(cond), "coverage": float(cov)}
                 for i, (c, cond, cov) in enumerate(comps)]

    records, done_cids = [], set()
    if os.path.exists(args.out):
        try:
            prev = json.load(open(args.out))
            if (len(prev.get("compositions", [])) == len(comp_meta) and
                    all(abs(a["conditioning"] - b["conditioning"]) < 1e-9
                        for a, b in zip(prev["compositions"], comp_meta))):
                records = prev["records"]; done_cids = {r["cid"] for r in records}
                print(f"resuming: {len(records)} runs / {len(done_cids)} comps done", flush=True)
        except Exception as e:
            print(f"(no usable checkpoint: {e})", flush=True)

    def save():
        json.dump({"records": records, "n_bits": N_BITS, "train_size": TRAIN,
                   "steps": args.steps, "seeds": args.seeds, "compositions": comp_meta},
                  open(args.out, "w"), indent=2)

    t0 = time.time(); total = len(comps) * args.seeds; done = len(records)
    for ci, (counts, cond, cov) in enumerate(comps):
        if ci in done_cids:
            continue
        for s in range(args.seeds):
            ds = build_from_config_counts(np.array(counts), N_BITS, s)
            cfg = ParityConfig(n_bits=N_BITS, support=(0, 1, 2, 3), train_size=int(np.sum(counts)),
                               test_size=2048, width=256, depth=2, lr=1e-3, weight_decay=1e-2,
                               steps=args.steps, batch_size=0, eval_every=200, seed=s, device=args.device)
            _, h = train_parity_on_inputs(ds.inputs, ds.labels, test.inputs, test.labels, cfg,
                                          early_stop_onset_threshold=0.95, early_stop_onset_window=3)
            r = detect_onset(h.eval_steps, h.test_acc, 0.95, 3)
            records.append({"cid": ci, "seed": s, "conditioning": float(cond), "coverage": float(cov),
                            "onset": r.onset_step if not r.censored else None,
                            "event": 0 if r.censored else 1, "max_step": r.max_step,
                            "best_test_acc": float(max(h.test_acc))})
            done += 1
            if done % 8 == 0 or done == total:
                ev = sum(x["event"] for x in records)
                print(f"[{done}/{total}] {time.time()-t0:.0f}s ci={ci} cond={cond:.4f} cov={cov:.3f} "
                      f"ev={0 if r.censored else 1} | total_events={ev}", flush=True)
        save()

    save()
    cond = np.array([r["conditioning"] for r in records]); cov = np.array([r["coverage"] for r in records])
    onset = np.array([r["onset"] if r["event"] else r["max_step"] for r in records])
    ev = np.array([r["event"] for r in records], dtype=float)
    print(f"\nn={len(records)} events={int(ev.sum())} collinearity={spearmanr(cond,cov).statistic:+.3f}")
    print(f"partial cond|cov event = {partial_spearman(cond, ev, cov):+.3f}")
    print(f"partial cov|cond event = {partial_spearman(cov, ev, cond):+.3f}")
    print(f"partial cond|cov onset = {partial_spearman(cond, onset, cov):+.3f}")
    print(f"partial cov|cond onset = {partial_spearman(cov, onset, cond):+.3f}")
    print(f"Wrote {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
