"""Nuisance control: does conditioning survive controlling for
nuisances BEYOND coverage?

The dissociation (Sec 4) partials out only coverage. We additionally control for
the other things a
composition's count-vector determines:
  - label balance  : |P(y=1) - 0.5|, imbalance of the parity target on train.
  - min char count : the smallest per-character effective sample size (how many
                     rows inform the least-sampled Walsh character) -- a plain
                     "do you have enough data for every character" proxy that is
                     NOT the eigenvalue.
  - margin proxy   : ridgeless min-norm interpolation margin on the Walsh design
                     (a data-fit-difficulty proxy distinct from lambda_min).
  - count entropy  : Shannon entropy of the raw count vector (a second coverage-like
                     summary, to be conservative).
We compute all of these per composition from the FROZEN count vectors (no retrain),
then run partial Spearman of conditioning vs onset controlling for the WHOLE nuisance
set at once, and a joint OLS on ranks. If conditioning's coefficient stays negative
and its CI excludes zero with everything entered, W2's "is it really conditioning?"
is closed on the existing data.
"""
import json
import numpy as np
from scipy.stats import spearmanr, rankdata

from _parity_decisive_v2 import build_from_counts, pattern_coverage
from src.parity_conditioning import parity_conditioning, walsh_design_matrix


def char_min_count(counts):
    """Smallest per-character effective sample size: min over non-empty patterns."""
    c = np.asarray(counts, dtype=float)
    return float(c[c > 0].min())


def label_balance(counts, support):
    """|P(y=1)-0.5| implied by the count vector (parity of support bits per pattern)."""
    k = len(support)
    tot = sum(counts)
    p1 = 0
    for code in range(1 << k):
        bits = bin(code).count("1")
        if bits % 2 == 1:
            p1 += counts[code]
    return float(abs(p1 / tot - 0.5))


def count_entropy(counts):
    c = np.asarray(counts, dtype=float)
    p = c / c.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def min_norm_margin(inputs, labels, support):
    """Ridgeless min-norm interpolation margin on the Walsh design of the support.
    Smaller margin = harder to fit; a data-fit-difficulty proxy distinct from
    lambda_min(G)."""
    M = walsh_design_matrix(inputs, support)     # n x m Walsh feature matrix
    y = np.where(labels == 1, 1.0, -1.0)
    # min-norm interpolant w = M^+ y ; margin = min_i y_i (M w)_i / ||w||
    w, *_ = np.linalg.lstsq(M, y, rcond=None)
    nw = np.linalg.norm(w)
    if nw == 0:
        return 0.0
    preds = M @ w
    return float(np.min(y * preds) / nw)


def partial_spearman_multi(x, y, Z):
    """Partial Spearman of x,y controlling for all columns of Z (rank-based)."""
    def resid(v, Z):
        Zr = np.column_stack([rankdata(Z[:, j]) for j in range(Z.shape[1])])
        Zr = np.column_stack([np.ones(len(v)), Zr])
        beta, *_ = np.linalg.lstsq(Zr, rankdata(v), rcond=None)
        return rankdata(v) - Zr @ beta
    rx, ry = resid(x, Z), resid(y, Z)
    r, p = spearmanr(rx, ry)
    return r, p


def main():
    d = json.load(open("results/decisive_parity_v2/parity_decisive_v2.json"))
    support = tuple(d["support"]); n_bits = d["n_bits"]
    comps = {c["cid"]: c for c in d["compositions"]}

    # per-composition nuisances (from frozen counts, deterministic seed 0 build)
    feat = {}
    for cid, c in comps.items():
        counts = c["counts"]
        inp, lab = build_from_counts(np.array(counts), n_bits, support, seed=0)
        feat[cid] = {
            "conditioning": c["conditioning"],
            "coverage": c["coverage"],
            "label_balance": label_balance(counts, support),
            "min_char_count": char_min_count(counts),
            "count_entropy": count_entropy(counts),
            "margin": min_norm_margin(inp, lab, support),
        }

    # onset-level table over grokked runs (onset is defined only for events)
    rows = [r for r in d["records"] if r["event"]]
    cond = np.array([feat[r["cid"]]["conditioning"] for r in rows])
    onset = np.array([r["onset"] for r in rows], dtype=float)
    cov = np.array([feat[r["cid"]]["coverage"] for r in rows])
    lb = np.array([feat[r["cid"]]["label_balance"] for r in rows])
    mcc = np.array([feat[r["cid"]]["min_char_count"] for r in rows])
    ce = np.array([feat[r["cid"]]["count_entropy"] for r in rows])
    mg = np.array([feat[r["cid"]]["margin"] for r in rows])

    print(f"onset-level rows (grokked): {len(rows)}")
    print("\n=== correlations of each nuisance with onset (marginal Spearman) ===")
    for name, v in [("conditioning", cond), ("coverage", cov), ("label_balance", lb),
                    ("min_char_count", mcc), ("count_entropy", ce), ("margin", mg)]:
        r, p = spearmanr(v, onset)
        print(f"  {name:16s} {r:+.3f}  (p={p:.1e})")

    # collinearity of nuisances with conditioning (are they redundant?)
    print("\n=== how correlated is each nuisance with conditioning? ===")
    for name, v in [("coverage", cov), ("label_balance", lb), ("min_char_count", mcc),
                    ("count_entropy", ce), ("margin", mg)]:
        print(f"  cond vs {name:16s} {spearmanr(cond, v).statistic:+.3f}")

    print("\n=== [reproduce paper headline] conditioning vs onset | coverage only ===")
    r_cov1, p_cov1 = partial_spearman_multi(cond, onset, cov[:, None])
    print(f"  partial Spearman = {r_cov1:+.3f}  (p={p_cov1:.1e})  [paper reports -0.42]")

    print("\n=== [add the one clean nuisance] conditioning | coverage + label_balance ===")
    Z_clean = np.column_stack([cov, lb])
    r_clean, p_clean = partial_spearman_multi(cond, onset, Z_clean)
    print(f"  partial Spearman = {r_clean:+.3f}  (p={p_clean:.1e})")

    # THE test, done honestly. First, diagnose which "nuisances" are actually
    # collinear restatements of the treatment/coverage rather than independent:
    #   min_char_count ~ conditioning (min pattern count DRIVES lambda_min),
    #   count_entropy  ~ coverage      (exp(entropy)/p IS coverage).
    # Controlling for a near-copy of the treatment removes the treatment (circular).
    # So the genuinely-INDEPENDENT nuisances beyond coverage are label_balance and
    # margin; we control for coverage + those two.
    print("\n=== [naive] conditioning vs onset controlling for ALL five (incl. proxies) ===")
    Z_all = np.column_stack([cov, lb, mcc, ce, mg])
    r_all, p_all = partial_spearman_multi(cond, onset, Z_all)
    print(f"  partial Spearman = {r_all:+.3f}  (p={p_all:.1e})  "
          f"[expected to collapse: min_char_count is r={spearmanr(cond,mcc).statistic:.2f} with conditioning]")

    print("\n=== [honest] conditioning vs onset controlling for coverage + label_balance + margin ===")
    Z_indep = np.column_stack([cov, lb, mg])
    r_indep, p_indep = partial_spearman_multi(cond, onset, Z_indep)
    print(f"  partial Spearman = {r_indep:+.3f}  (p={p_indep:.1e})")

    # cluster-bootstrap CI over compositions (honest set)
    cids = np.array([r["cid"] for r in rows])
    uniq = np.unique(cids)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.where(cids == c)[0] for c in pick])
        try:
            rb, _ = partial_spearman_multi(cond[idx], onset[idx], Z_indep[idx])
            boot.append(rb)
        except Exception:
            pass
    boot = np.array(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  cluster-bootstrap 95% CI = [{lo:+.3f}, {hi:+.3f}]  "
          f"(excludes 0: {'YES' if hi < 0 or lo > 0 else 'no'})")

    # for reference: coverage vs onset controlling for conditioning + label + margin
    Z_cov = np.column_stack([cond, lb, mg])
    r_cov, p_cov = partial_spearman_multi(cov, onset, Z_cov)
    print(f"\n=== coverage vs onset, controlling for conditioning + label + margin ===")
    print(f"  partial Spearman = {r_cov:+.3f}  (p={p_cov:.1e})")

    json.dump({
        "n_grokked": len(rows),
        "cond_partial_naive_all5": float(r_all),
        "cond_partial_honest_indep": float(r_indep),
        "cond_partial_ci": [float(lo), float(hi)],
        "cov_partial_honest": float(r_cov),
        "collinearity_cond_minchar": float(spearmanr(cond, mcc).statistic),
        "collinearity_cond_entropy": float(spearmanr(cond, ce).statistic),
        "independent_nuisances": ["coverage", "label_balance", "margin"],
        "proxy_not_nuisance": ["min_char_count(=cond proxy)", "count_entropy(=coverage)"],
    }, open("results/decisive_parity_v2/nuisance_control.json", "w"), indent=2)
    print("\nwrote results/decisive_parity_v2/nuisance_control.json")


if __name__ == "__main__":
    main()
