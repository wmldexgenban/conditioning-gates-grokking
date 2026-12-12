"""Test the unifying hypothesis: on a NON-orthogonal task the correct spectral timescale
variable is not the plain min-eigenvalue of the training feature-Gram, but the
GENERALIZED min-eigenvalue of the training Gram RELATIVE to the population (test)
feature-Gram: lambda_min(G_train, G_pop) = min-eig of G_pop^{-1/2} G_train G_pop^{-1/2}.

Motivation. The theory says: the conditioning of the generalizing design sets the
grokking timescale. "Conditioning" must be measured in the geometry the model must
generalize to -- the population feature covariance. On an ORTHOGONAL task (parity,
Walsh characters) the population Gram is the identity, so the generalized eigenvalue
reduces to the plain min-eig we already used (parity results unchanged). On a
NON-orthogonal task (overlapping conjunctions) the population Gram is non-diagonal, so
the plain min-eig of G_train is the WRONG object: a low-coverage design can be
well-conditioned in isolation yet poorly aligned with the population geometry. The
generalized eigenvalue corrects exactly this misalignment -- and if coverage was only a
proxy for that misalignment, the generalized conditioning should absorb it and predict
grok as a SINGLE gate on both tasks.

This is a pure linear-algebra recomputation on the existing capstone_v3 runs -- no GPU.
If the generalized conditioning is a single gate (grok iff gen_cond > threshold,
regardless of coverage), the two-gate appearance was a measurement error in the
conditioning variable, not a second mechanism. If it is NOT, we honestly keep two gates.
"""
import json
import numpy as np
from itertools import combinations
from scipy.stats import spearmanr, rankdata

from src.composition_task import CONJ_PAIRS, SIGNAL_BITS


def config_bits(code):
    return np.array([(code >> j) & 1 for j in range(4)], dtype=np.int64)


PHI = np.stack([np.array([config_bits(c)[a] & config_bits(c)[b] for a, b in CONJ_PAIRS])
                for c in range(16)], axis=0)  # (16,3) conjunction features per config
_phi_pm = 1.0 - 2.0 * PHI
_COLS = []
for _r in range(1, 4):
    for _combo in combinations(range(3), _r):
        _COLS.append(np.prod(_phi_pm[:, list(_combo)], axis=1))
M16 = np.stack(_COLS, axis=1) / np.sqrt(7)  # (16,7) product-feature design per config

# population (test = uniform over 16 configs) feature Gram
G_POP = (M16.T @ M16) / 16.0
# symmetric inverse-sqrt whitening
_w, _V = np.linalg.eigh(G_POP)
_w = np.clip(_w, 1e-12, None)
WHITEN = _V @ np.diag(_w ** -0.5) @ _V.T  # G_pop^{-1/2}


def gen_conditioning(counts):
    """Generalized min-eig of G_train relative to G_pop."""
    counts = np.asarray(counts, float)
    p = counts / counts.sum()
    G_train = (M16 * p[:, None]).T @ M16
    A = WHITEN @ G_train @ WHITEN
    return float(np.linalg.eigvalsh(A).min())


def plain_conditioning(counts):
    counts = np.asarray(counts, float)
    p = counts / counts.sum()
    G_train = (M16 * p[:, None]).T @ M16
    return float(np.linalg.eigvalsh(G_train).min())


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]; be, *_ = np.linalg.lstsq(b1, a, rcond=None); return a - b1 @ be
    ex, ey = resid(rx, rz), resid(ry, rz)
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12: return 0.0
    return float(np.corrcoef(ex, ey)[0, 1])


def main():
    d = json.load(open("results/capstone_v3/capstone_v3.json"))
    recs = d["records"]
    comps = {c["cid"]: c for c in d["compositions"]}
    from collections import defaultdict
    byc = defaultdict(list)
    for r in recs:
        byc[r["cid"]].append(r)

    rows = []
    for cid, rr in byc.items():
        counts = comps[cid]["counts"]
        gen = gen_conditioning(counts)
        plain = plain_conditioning(counts)
        cov = rr[0]["coverage"]
        gr = sum(x["event"] for x in rr) / len(rr)
        rows.append((cid, gen, plain, cov, gr))
    rows.sort(key=lambda z: z[1])  # by generalized conditioning

    print("cid  GEN_cond   plain_cond  cov    grok_rate")
    for cid, gen, plain, cov, gr in rows:
        mark = ""
        if gr > 0.5 and gen < 0.02:
            mark = ""
        print(f"{cid:2d}  {gen:.5f}   {plain:.5f}    {cov:.3f}  {gr:.2f}{mark}")

    gen = np.array([r[1] for r in rows]); plain = np.array([r[2] for r in rows])
    cov = np.array([r[3] for r in rows]); gr = np.array([r[4] for r in rows])

    print("\n=== is GENERALIZED conditioning a single gate? ===")
    grok = gr > 0.5
    if grok.any() and (~grok).any():
        print(f"  grok comps:     gen_cond in [{gen[grok].min():.5f}, {gen[grok].max():.5f}]")
        print(f"  non-grok comps: gen_cond in [{gen[~grok].min():.5f}, {gen[~grok].max():.5f}]")
        # separation quality: does a single threshold separate them?
        order = np.argsort(gen)
        best_acc, best_thr = 0, None
        for i in range(len(gen)):
            thr = gen[order][i]
            pred = gen >= thr
            acc = (pred == grok).mean()
            if acc > best_acc:
                best_acc, best_thr = acc, thr
        print(f"  best single-threshold separation acc = {best_acc:.2f} at gen_cond={best_thr:.5f}")

    print("\n=== correlations with grok rate (per-composition) ===")
    print(f"  GEN_cond  ~ grok: Spearman {spearmanr(gen, gr).statistic:+.3f}")
    print(f"  plain_cond~ grok: Spearman {spearmanr(plain, gr).statistic:+.3f}")
    print(f"  coverage  ~ grok: Spearman {spearmanr(cov, gr).statistic:+.3f}")

    print("\n=== does coverage add anything ONCE gen_cond is controlled? ===")
    print(f"  partial gen_cond | cov  = {partial_spearman(gen, gr, cov):+.3f}")
    print(f"  partial cov | gen_cond  = {partial_spearman(cov, gr, gen):+.3f}   <- should collapse if gen_cond absorbs coverage")
    print(f"  (for contrast) partial plain_cond|cov = {partial_spearman(plain, gr, cov):+.3f}")
    print(f"  (for contrast) partial cov|plain_cond = {partial_spearman(cov, gr, plain):+.3f}")

    print(f"\n  collinearity gen_cond~cov = {spearmanr(gen, cov).statistic:+.3f}")

    json.dump({"rows": [{"cid": r[0], "gen_cond": r[1], "plain_cond": r[2],
                         "coverage": r[3], "grok_rate": r[4]} for r in rows],
               "partial_gencond_cov": partial_spearman(gen, gr, cov),
               "partial_cov_gencond": partial_spearman(cov, gr, gen)},
              open("results/capstone_v3/gen_conditioning.json", "w"), indent=2)
    print("\nwrote results/capstone_v3/gen_conditioning.json")


if __name__ == "__main__":
    main()
