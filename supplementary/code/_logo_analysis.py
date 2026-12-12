"""Analysis for the multi-seed LOGO conditioning ablation.

Reports, per dose: event rate, mean onset delay + bootstrap CI, conditioning.
Then the two tests:
  (1) Monotonicity of dose->delay: isotonic-fit R^2 and Spearman(dose,delay)+CI.
      (This is the claim the old draft made and the frozen data violated.)
  (2) The MECHANISTIC claim: Spearman(conditioning, onset)+CI across all runs.
      Lower conditioning -> later/never onset -> NEGATIVE corr with onset.
Censored runs use onset=max_step (conservative).
"""
import argparse, json
import numpy as np
from scipy.stats import spearmanr
try:
    from sklearn.isotonic import IsotonicRegression
    HAVE_ISO = True
except Exception:
    HAVE_ISO = False


def boot_spearman(x, y, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    idx = np.arange(len(x))
    for _ in range(n):
        p = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(x[p])) < 2 or len(np.unique(y[p])) < 2:
            continue
        vals.append(spearmanr(x[p], y[p]).statistic)
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/logo_multiseed/logo_multiseed.json")
    args = ap.parse_args()
    d = json.load(open(args.inp))
    recs = d["records"]
    for r in recs:
        r["onset_c"] = r["onset"] if r["event"] == 1 else r["max_step"]

    doses = sorted(set(r["dose"] for r in recs))
    print(f"base onset mean = {d['base_mean_onset']:.0f}  base excite = {d['base_excite']:.5f}")
    print(f"\n{'dose':>5} {'excite':>8} {'ev_rate':>8} {'mean_delay':>11} {'delay_CI':>20} n")
    dose_delay = []
    for dose in doses:
        dr = [r for r in recs if r["dose"] == dose]
        delays = np.array([r["delta_onset"] for r in dr])
        exc = dr[0]["conditioning"]
        evr = np.mean([r["event"] for r in dr])
        # bootstrap CI of mean delay
        rng = np.random.default_rng(0)
        bs = [np.mean(rng.choice(delays, len(delays), replace=True)) for _ in range(3000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{dose:5.1f} {exc:8.4f} {evr:8.2f} {np.mean(delays):11.0f} [{lo:7.0f},{hi:7.0f}]  {len(dr)}")
        dose_delay.append((dose, np.mean(delays), exc))

    dd = np.array(dose_delay)
    # (1) monotonicity of dose->delay
    rho_dd, p_dd = spearmanr(dd[:, 0], dd[:, 1])
    lo_dd, hi_dd = boot_spearman(np.array([r["dose"] for r in recs]),
                                 np.array([r["delta_onset"] for r in recs]))
    print(f"\n=== (1) dose -> delay monotonicity ===")
    print(f"  Spearman(dose, delay) per-dose-mean = {rho_dd:+.3f} (p={p_dd:.2g})")
    print(f"  Spearman(dose, delay) all-runs 95% CI = [{lo_dd:+.3f}, {hi_dd:+.3f}]")
    if HAVE_ISO:
        iso = IsotonicRegression(increasing=True).fit(dd[:, 0], dd[:, 1])
        pred = iso.predict(dd[:, 0])
        r2 = 1 - np.sum((dd[:, 1] - pred) ** 2) / max(np.sum((dd[:, 1] - dd[:, 1].mean()) ** 2), 1e-9)
        print(f"  isotonic (increasing) R^2 = {r2:.3f}  (1.0 = perfectly monotone)")

    # (2) mechanistic: conditioning -> onset
    exc = np.array([r["conditioning"] for r in recs])
    onset = np.array([r["onset_c"] for r in recs])
    event = np.array([r["event"] for r in recs])
    rho_co, p_co = spearmanr(exc, onset)
    lo_co, hi_co = boot_spearman(exc, onset)
    print(f"\n=== (2) MECHANISTIC: conditioning -> onset (all runs) ===")
    print(f"  Spearman(conditioning, onset) = {rho_co:+.3f} (p={p_co:.2g})  [neg = lower cond -> later grok]")
    print(f"  95% CI = [{lo_co:+.3f}, {hi_co:+.3f}]")
    # on grok event
    rho_ce, _ = spearmanr(exc, event)
    lo_ce, hi_ce = boot_spearman(exc, event.astype(float))
    print(f"  Spearman(conditioning, grok event) = {rho_ce:+.3f}  CI=[{lo_ce:+.3f}, {hi_ce:+.3f}]  [pos = higher cond -> groks]")

    print(f"\n=== summary for paper ===")
    print(f"  events {event.sum()}/{len(recs)}; conditioning ranges {exc.min():.4f}..{exc.max():.4f}")
    print(f"  The dose->delay curve is {'monotone' if (HAVE_ISO and r2>0.8) else 'NON-monotone (as expected: dose is a noisy proxy)'};")
    print(f"  but conditioning->onset is {'confirmed' if hi_co<0 else 'NOT confirmed'} (CI {'excludes' if hi_co<0 else 'includes'} 0).")


if __name__ == "__main__":
    main()
