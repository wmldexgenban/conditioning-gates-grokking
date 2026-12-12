"""Map the achievable (coverage, conditioning) region for k=4 sparse parity, and hunt
the decoupling corners the Dirichlet sampler misses.

The k=4 decisive run (_parity_decisive_v2.py --band
none) draws the 16-pattern marginal from a Dirichlet pool, which ties coverage
(marginal entropy) to conditioning (min-eig of the Walsh Gram over 15 support
characters). Measured collinearity in that run was +0.865 -- essentially collinear, so
the partial correlation cannot attribute credit (exactly the group-task pathology).

For k=3 the Dirichlet pool happened to decouple well because with only 7 characters a
skewed 8-pattern marginal can still be well-conditioned. For k=4 (15 characters, 16
patterns) a skewed marginal almost always drops BOTH together. We test whether a
STRUCTURED search can reach the high-coverage/low-conditioning and
low-coverage/high-conditioning corners, as it did for the conjunction task.

Coverage is symmetric in the pattern marginal (entropy, relabel-invariant); conditioning
is asymmetric (depends on which of the 16 patterns carry mass, via the Walsh Gram). So
their level sets differ and a structured search should move one while fixing the other.
Pure CPU -- no training. If the corners exist, a decoupled k=4 rerun is worth the GPU;
if they don't, k=4 genuinely cannot decouple and we say so honestly.
"""
import json, os
import numpy as np
from itertools import combinations

from src.parity_conditioning import parity_conditioning, support_pattern_rank

N_BITS = 20
SUPPORT = (0, 3, 7, 11)
K = 4
NPAT = 1 << K  # 16
TRAIN = 768


def build_inputs(counts, seed=0):
    rng = np.random.default_rng(seed)
    total = int(counts.sum())
    inp = rng.integers(0, 2, size=(total, N_BITS), dtype=np.int64)
    sl = list(SUPPORT)
    row = 0
    for code in range(NPAT):
        bits = [(code >> j) & 1 for j in range(K)]
        for _ in range(int(counts[code])):
            inp[row, sl] = bits
            row += 1
    return inp


def coverage_of(counts):
    counts = np.asarray(counts, float)
    p = counts / counts.sum()
    pos = p > 0
    ent = -np.sum(p[pos] * np.log(p[pos]))
    return float(np.exp(ent) / NPAT)


def sig(counts):
    inp = build_inputs(counts)
    if not support_pattern_rank(inp, SUPPORT)["full_rank"]:
        return None
    return parity_conditioning(inp, SUPPORT), coverage_of(counts)


def counts_from_p(p, train=TRAIN):
    c = np.maximum(np.round(p * (train - NPAT)).astype(np.int64), 0)
    c[(p > 1e-9) & (c < 1)] = 1
    while c.sum() > train: c[int(np.argmax(c))] -= 1
    while c.sum() < train: c[int(np.argmax(np.where(c > 0, p, -1.0)))] += 1
    return c


def main():
    rng = np.random.default_rng(11)

    # Which single patterns, when down-weighted, most hurt conditioning?  The Walsh
    # design over 15 nonempty support-subset characters is worst-conditioned when the
    # marginal is far from uniform in a way that makes one character direction weak.
    # We hunt corners empirically.

    dir_pts, locov_hicond, hicov_locond = [], [], []

    # 1) Dirichlet baseline (what the failed run used)
    for _ in range(6000):
        a = float(np.exp(rng.uniform(np.log(0.05), np.log(10.0))))
        s = sig(counts_from_p(rng.dirichlet(np.full(NPAT, a))))
        if s: dir_pts.append(s)

    # 2) high-coverage / LOW-conditioning hunt: keep entropy high (spread mass over many
    #    patterns) but create a near-linear-dependence among characters by pairing mass
    #    on patterns that differ in a single support bit (weakens one Walsh direction).
    for _ in range(6000):
        p = rng.dirichlet(np.full(NPAT, rng.uniform(3.0, 30.0)))  # high entropy base
        # push mass toward a codimension-1 subcube (fix one support bit) to weaken a mode
        bit = rng.integers(0, K)
        mask = np.array([(code >> bit) & 1 for code in range(NPAT)])
        side = rng.integers(0, 2)
        boost = 1.0 + rng.uniform(0.5, 3.0) * (mask == side)
        p = p * boost; p = p / p.sum()
        s = sig(counts_from_p(p))
        if s: hicov_locond.append(s)

    # 3) low-coverage / HIGH-conditioning hunt: few patterns but chosen so the Walsh
    #    subdesign stays well-conditioned (spread over a well-separated subset).
    for _ in range(6000):
        kk = rng.integers(8, 13)
        subset = rng.choice(NPAT, size=int(kk), replace=False)
        p = np.zeros(NPAT); p[subset] = rng.dirichlet(np.full(int(kk), rng.uniform(4.0, 40.0)))
        s = sig(counts_from_p(p))
        if s: locov_hicond.append(s)

    def rep(name, pts):
        if not pts:
            print(f"{name}: none full-rank"); return
        c = np.array([x[0] for x in pts]); v = np.array([x[1] for x in pts])
        print(f"{name}: n={len(pts):4d} cond[{c.min():.4f},{c.max():.4f}] cov[{v.min():.3f},{v.max():.3f}]")

    print("=== proposals ===")
    rep("dirichlet (failed run)", dir_pts)
    rep("hunt hi-cov/lo-cond", hicov_locond)
    rep("hunt lo-cov/hi-cond", locov_hicond)

    allp = dir_pts + hicov_locond + locov_hicond
    cond = np.array([x[0] for x in allp]); cov = np.array([x[1] for x in allp])
    print("\n=== achievable conditioning spread per coverage band (union) ===")
    for lo, hi in [(0.5,0.62),(0.62,0.74),(0.74,0.86),(0.86,0.94),(0.94,1.001)]:
        m = (cov >= lo) & (cov < hi)
        if m.sum() < 3:
            print(f"  cov[{lo:.2f},{hi:.2f}]: n={m.sum()}"); continue
        cm = cond[m]
        print(f"  cov[{lo:.2f},{hi:.2f}]: n={m.sum():4d} cond[{cm.min():.4f},{cm.max():.4f}] spread={cm.max()/max(cm.min(),1e-9):.0f}x")

    # the decisive corner: high coverage with conditioning BELOW the grok boundary
    print("\n=== CORNER: does high-cov/low-cond exist (what Dirichlet missed)? ===")
    hc = cov > 0.80
    if hc.any():
        j = np.argmin(np.where(hc, cond, np.inf))
        print(f"  min-cond at cov>0.80: cov={cov[j]:.3f} cond={cond[j]:.4f}")
    from scipy.stats import spearmanr
    print(f"\n  union collinearity cond~cov = {spearmanr(cond,cov).statistic:+.3f}  (Dirichlet-only was +0.865)")

    os.makedirs("results/k4_region", exist_ok=True)
    json.dump({"cond": cond.tolist(), "cov": cov.tolist()}, open("results/k4_region/region.json", "w"))
    print("\nwrote results/k4_region/region.json")


if __name__ == "__main__":
    main()
