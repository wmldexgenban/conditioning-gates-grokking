"""Second, structurally distinct non-orthogonal composition task.

The proposed gated hierarchy (coverage is a precondition, conditioning is the
timescale gate above it) was first studied on a
single conjunction task (src/composition_task.py): three PAIRWISE conjunctions
in a CHAIN (b0&b1, b1&b2, b2&b3 -- each shares one bit with its neighbor only).
If that specific overlap graph is what produces the two-gate picture, it could
be a one-off. This script runs the identical decisive protocol (coverage-
conditioning decoupled sampler + partial Spearman + within-matched-coverage
check) on src/composition_task2.py, which keeps the same arity (pairwise AND)
but changes the overlap TOPOLOGY to a STAR: b0&b1, b0&b2, b0&b3 (all three
conjunctions share the same central bit, so every pair overlaps, not just
neighbors).

Usage: python _capstone_task2.py --verify        # GPU-free geometry check
       python _capstone_task2.py --pilot         # 3 comps x 3 seeds smoke test
       python _capstone_task2.py --seeds 8 --device cuda
"""
import argparse, json, os, time
from itertools import combinations
import numpy as np
from scipy.stats import rankdata, spearmanr

from src.composition_task2 import build_from_config_counts, make_test_set, CONJ_PAIRS
from src.parity_task import ParityConfig, train_parity_on_inputs
from src.onset import detect_onset

N_BITS = 20
TRAIN = 768
N_CONFIGS = 16


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]; be, *_ = np.linalg.lstsq(b1, a, rcond=None); return a - b1 @ be
    ex, ey = resid(rx, rz), resid(ry, rz)
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12: return 0.0
    return float(np.corrcoef(ex, ey)[0, 1])


def config_bits(code):
    return np.array([(code >> j) & 1 for j in range(4)], dtype=np.int64)


PHI = np.stack([np.array([config_bits(code)[a] & config_bits(code)[b]
                          for a, b in CONJ_PAIRS]) for code in range(N_CONFIGS)], axis=0)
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
    cov = float(np.exp(ent) / N_CONFIGS)
    gram = (_M16 * p[:, None]).T @ _M16
    cond = float(np.linalg.eigvalsh(gram).min() + 1e-8)
    rank = int(np.linalg.matrix_rank(_M16[pos]))
    return cond, cov, rank


def counts_from_p(p, train=TRAIN):
    c = np.maximum(np.round(p * (train - N_CONFIGS)).astype(np.int64), 0)
    c[(p > 1e-9) & (c < 1)] = 1
    while c.sum() > train: c[int(np.argmax(c))] -= 1
    while c.sum() < train: c[int(np.argmax(np.where(c > 0, p, -1.0)))] += 1
    return c


def build_pool(seed=7, n_each=6000):
    rng = np.random.default_rng(seed)
    # configs where all three star-features collinear at once (b1==b2==b3, i.e.
    # phi1=b0&b1, phi2=b0&b2, phi3=b0&b3 pairwise-equal) drive conditioning low
    # while b0=1 keeps them all "live"; find them by direct check.
    collinear = [code for code in range(N_CONFIGS) if PHI[code, 0] == PHI[code, 1] == PHI[code, 2]]
    others = [c for c in range(N_CONFIGS) if c not in collinear]
    pool = []

    def add(c):
        cond, cov, rank = cond_cov_fast(c)
        if rank == 7:
            pool.append((c.astype(np.int64), cond, cov))

    for _ in range(n_each):
        a = float(np.exp(rng.uniform(np.log(0.05), np.log(12.0))))
        add(counts_from_p(rng.dirichlet(np.full(N_CONFIGS, a))))
    for _ in range(n_each):
        p = np.zeros(N_CONFIGS)
        base = rng.dirichlet(np.full(len(collinear), rng.uniform(2.0, 20.0)))
        leak = rng.uniform(0.0, 0.35)
        p[collinear] = base * (1.0 - leak)
        if leak > 1e-6:
            p[others] = rng.dirichlet(np.full(len(others), rng.uniform(0.5, 8.0))) * leak
        add(counts_from_p(p / p.sum()))
    for _ in range(n_each):
        k = int(rng.integers(7, 11))
        subset = rng.choice(N_CONFIGS, size=k, replace=False)
        p = np.zeros(N_CONFIGS); p[subset] = rng.dirichlet(np.full(k, rng.uniform(4.0, 40.0)))
        add(counts_from_p(p))
    return pool


def make_configs(seed=7, cov_bins=(0.55, 0.66, 0.77, 0.88), per_bin=9, n_anchor_full=3):
    pool = build_pool(seed)
    picked = []
    for lo, hi in zip(cov_bins[:-1], cov_bins[1:]):
        cell = [pc for pc in pool if lo <= pc[2] < hi]
        if len(cell) < per_bin:
            continue
        cell.sort(key=lambda pc: pc[1])
        idx = np.unique(np.round(np.linspace(0, len(cell) - 1, per_bin)).astype(int))
        for i in idx:
            picked.append(cell[i])
    full = [pc for pc in pool if pc[2] >= 0.93]
    if full:
        full.sort(key=lambda pc: -pc[2])
        for i in np.unique(np.round(np.linspace(0, len(full) - 1, n_anchor_full)).astype(int)):
            picked.append(full[i])
    seen, out = set(), []
    for c, cond, cov in picked:
        k = (round(cond, 6), round(cov, 4))
        if k in seen: continue
        seen.add(k); out.append((c, cond, cov))
    out.sort(key=lambda pc: (pc[2], pc[1]))
    return out


def verify(comps):
    cond = np.array([c[1] for c in comps]); cov = np.array([c[2] for c in comps])
    print(f"\n{len(comps)} comps; cond[{cond.min():.6f},{cond.max():.4f}] cov[{cov.min():.3f},{cov.max():.3f}]")
    print(f"collinearity Spearman(cond,cov) = {spearmanr(cond,cov).statistic:+.3f}  (want |.|<0.5)")
    core = [c for c in comps if c[2] < 0.90]
    ccond = np.array([c[1] for c in core]); ccov = np.array([c[2] for c in core])
    print(f"core (cov<0.90): n={len(core)} collinearity={spearmanr(ccond,ccov).statistic:+.3f}")
    print("\nmatched-coverage conditioning spread per bin:")
    for lo, hi in [(0.55,0.66),(0.66,0.77),(0.77,0.88),(0.90,1.001)]:
        m = (cov >= lo) & (cov < hi)
        if m.sum() < 2:
            print(f"  cov[{lo:.2f},{hi:.2f}]: n={m.sum()}"); continue
        cm = cond[m]
        print(f"  cov[{lo:.2f},{hi:.2f}]: n={m.sum():2d} cond[{cm.min():.6f},{cm.max():.4f}] "
              f"spread={cm.max()/max(cm.min(),1e-9):.0f}x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--pilot", action="store_true", help="tiny 3-comp x 3-seed smoke test")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/capstone_task2/capstone_task2.json")
    args = ap.parse_args()

    comps = make_configs()
    if args.verify:
        verify(comps); return

    verify(comps)
    if args.pilot:
        comps = [comps[0], comps[len(comps)//2], comps[-1]]
        args.seeds = 3

    test = make_test_set(N_BITS, 2048, 999)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    comp_meta = [{"cid": i, "counts": c.tolist(), "conditioning": float(cond), "coverage": float(cov)}
                 for i, (c, cond, cov) in enumerate(comps)]

    records, done_cids = [], set()
    if os.path.exists(args.out) and not args.pilot:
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
                               test_size=2048, width=256, depth=2, lr=1e-3, weight_decay=1e-1,
                               steps=args.steps, batch_size=0, eval_every=200, seed=s, device=args.device)
            _, h = train_parity_on_inputs(ds.inputs, ds.labels, test.inputs, test.labels, cfg,
                                          early_stop_onset_threshold=0.95, early_stop_onset_window=3)
            r = detect_onset(h.eval_steps, h.test_acc, 0.95, 3)
            records.append({"cid": ci, "seed": s, "conditioning": float(cond), "coverage": float(cov),
                            "onset": r.onset_step if not r.censored else None,
                            "event": 0 if r.censored else 1, "max_step": r.max_step,
                            "best_test_acc": float(max(h.test_acc))})
            done += 1
            print(f"[{done}/{total}] {time.time()-t0:.0f}s ci={ci} cond={cond:.6f} cov={cov:.3f} "
                  f"ev={0 if r.censored else 1} best_acc={max(h.test_acc):.3f}", flush=True)
        if not args.pilot:
            save()

    if not args.pilot:
        save()
    cond = np.array([r["conditioning"] for r in records]); cov = np.array([r["coverage"] for r in records])
    onset = np.array([r["onset"] if r["event"] else r["max_step"] for r in records])
    ev = np.array([r["event"] for r in records], dtype=float)
    print(f"\nn={len(records)} events={int(ev.sum())} collinearity={spearmanr(cond,cov).statistic:+.3f}")
    if len(set(np.round(cov,6))) > 1 and len(set(np.round(cond,6))) > 1:
        print(f"partial cond|cov event = {partial_spearman(cond, ev, cov):+.3f}")
        print(f"partial cov|cond event = {partial_spearman(cov, ev, cond):+.3f}")
    print(f"Wrote {args.out} ({time.time()-t0:.0f}s)" if not args.pilot else "(pilot, not saved)")


if __name__ == "__main__":
    main()
