"""Permutation nulls and confidence intervals for the concordance statistics.

The paper quotes concordances (0.88 conditioning axis, 0.66 'invariant' token axis,
0.95 parity) without a null. A concordance of 0.66 is above chance (0.5) so calling
the token axis 'invariant' needs a permutation test. Here we compute, for each
concordance-style claim we can reconstruct, a permutation null distribution and a
bootstrap CI, and report the p-value against the null.

Data sources:
  - decisive parity: censored-rank concordance between conditioning and onset,
    with a permutation null (shuffle conditioning vs onset).
"""
import json
import numpy as np
from scipy.stats import spearmanr


def censored_concordance(pred, dur, ev):
    """Fraction of comparable pairs (at least one event, distinct) where higher
    pred => earlier onset. Comparable = the earlier one is an event."""
    n = len(pred); num = den = 0
    for i in range(n):
        for j in range(n):
            if i == j: continue
            # j is comparable if dur[j] < dur[i] and ev[j]==1 (j grokked first)
            if ev[j] == 1 and dur[j] < dur[i]:
                den += 1
                if pred[j] > pred[i]:
                    num += 1
                elif pred[j] == pred[i]:
                    num += 0.5
    return num / den if den else float("nan")


def main():
    d = json.load(open("results/decisive_parity/parity_decisive.json"))
    recs = d["records"]
    cond = np.array([r["conditioning"] for r in recs])
    cov = np.array([r["coverage"] for r in recs])
    dur = np.array([r["onset"] if r["event"] == 1 else r["max_step"] for r in recs])
    ev = np.array([r["event"] for r in recs])

    c_cond = censored_concordance(cond, dur, ev)
    c_cov = censored_concordance(cov, dur, ev)
    print(f"censored concordance conditioning->onset = {c_cond:.3f}")
    print(f"censored concordance coverage->onset     = {c_cov:.3f}")

    # permutation null: shuffle predictor labels, recompute concordance
    rng = np.random.default_rng(0)
    null_cond = []
    for _ in range(2000):
        perm = rng.permutation(len(cond))
        null_cond.append(censored_concordance(cond[perm], dur, ev))
    null_cond = np.array(null_cond)
    p_cond = float(np.mean(np.abs(null_cond - 0.5) >= abs(c_cond - 0.5)))
    print(f"\nconditioning concordance permutation null: mean={null_cond.mean():.3f} "
          f"sd={null_cond.std():.3f}  two-sided p={p_cond:.4f}")

    # bootstrap CI of the conditioning concordance
    boot = []
    idx = np.arange(len(cond))
    for _ in range(2000):
        p = rng.choice(idx, len(idx), replace=True)
        boot.append(censored_concordance(cond[p], dur[p], ev[p]))
    boot = np.array(boot); boot = boot[~np.isnan(boot)]
    print(f"conditioning concordance bootstrap 95% CI = [{np.percentile(boot,2.5):.3f}, {np.percentile(boot,97.5):.3f}]")

    json.dump({"concordance_conditioning": c_cond, "concordance_coverage": c_cov,
               "perm_null_mean": float(null_cond.mean()), "perm_null_sd": float(null_cond.std()),
               "perm_p": p_cond,
               "bootstrap_ci": [float(np.percentile(boot,2.5)), float(np.percentile(boot,97.5))]},
              open("results/decisive_parity/concordance_null.json", "w"), indent=2)
    print("\nwrote results/decisive_parity/concordance_null.json")


if __name__ == "__main__":
    main()
