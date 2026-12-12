"""Analysis for the decisive coverage-vs-conditioning experiment.

The verdict statistic: PARTIAL Spearman correlation of onset against each of
conditioning and coverage, controlling for the other. Whichever predictor
retains a significant partial association with onset (correct sign: higher
conditioning -> earlier onset -> NEGATIVE corr with onset step) is the true
control variable.

We also report:
  - within-token-axis Spearman(conditioning, onset)  [coverage held ~fixed]
  - within-output-axis Spearman for reference
  - bootstrap CIs (cluster bootstrap over (p,axis,skew) subset cells)
  - censoring handling: censored runs get onset=max_step (conservative).
"""
import argparse, json
import numpy as np
from scipy.stats import spearmanr, rankdata


def partial_spearman(x, y, z):
    """Partial Spearman corr(x,y | z) via rank-residuals."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    # residualize rx and ry on rz (linear on ranks)
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]
        beta, *_ = np.linalg.lstsq(b1, a, rcond=None)
        return a - b1 @ beta
    ex = resid(rx, rz)
    ey = resid(ry, rz)
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
        return 0.0
    return float(np.corrcoef(ex, ey)[0, 1])


def cluster_bootstrap_partial(cells, key_x, key_y, key_z, n_boot=2000, seed=0):
    """Bootstrap resampling whole subset cells (clusters) to respect non-independence."""
    rng = np.random.default_rng(seed)
    cell_ids = list(cells.keys())
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(cell_ids), size=len(cell_ids), replace=True)
        xs, ys, zs = [], [], []
        for idx in pick:
            rows = cells[cell_ids[idx]]
            for r in rows:
                xs.append(r[key_x]); ys.append(r[key_y]); zs.append(r[key_z])
        if len(set(np.round(zs, 6))) < 2:
            continue
        vals.append(partial_spearman(np.array(xs), np.array(ys), np.array(zs)))
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), float(np.median(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/decisive/decisive.json")
    args = ap.parse_args()
    data = json.load(open(args.inp))
    recs = data["records"]

    # onset with censoring -> conservative max_step
    for r in recs:
        r["onset_c"] = r["onset"] if r["event"] == 1 else r["max_step"]

    cond = np.array([r["conditioning"] for r in recs])
    cov = np.array([r["coverage"] for r in recs])
    onset = np.array([r["onset_c"] for r in recs])
    event = np.array([r["event"] for r in recs])

    n = len(recs)
    print(f"n={n} runs, events(grok)={event.sum()}, censored={n-event.sum()}")
    print(f"conditioning range {cond.min():.5f}..{cond.max():.5f}")
    print(f"coverage     range {cov.min():.5f}..{cov.max():.5f}")

    # marginal
    rc_cond = spearmanr(cond, onset)
    rc_cov = spearmanr(cov, onset)
    print(f"\n=== MARGINAL Spearman vs onset (negative = earlier grok when predictor high) ===")
    print(f"  conditioning vs onset : rho={rc_cond.statistic:+.3f}  p={rc_cond.pvalue:.2g}")
    print(f"  coverage     vs onset : rho={rc_cov.statistic:+.3f}  p={rc_cov.pvalue:.2g}")

    # PARTIAL — the verdict (on onset, censored=max_step)
    ps_cond = partial_spearman(cond, onset, cov)
    ps_cov = partial_spearman(cov, onset, cond)
    print(f"\n=== PARTIAL Spearman on ONSET (THE VERDICT) ===")
    print(f"  conditioning vs onset | coverage     : {ps_cond:+.3f}")
    print(f"  coverage     vs onset | conditioning : {ps_cov:+.3f}")

    # PARTIAL on the binary GROK event (immune to max_step artifact). Higher
    # predictor -> more likely to grok -> POSITIVE partial corr with event.
    pe_cond = partial_spearman(cond, event.astype(float), cov)
    pe_cov = partial_spearman(cov, event.astype(float), cond)
    print(f"\n=== PARTIAL Spearman on GROK EVENT (censoring-robust) ===")
    print(f"  conditioning vs grok | coverage     : {pe_cond:+.3f}  (theory: positive)")
    print(f"  coverage     vs grok | conditioning : {pe_cov:+.3f}")

    # cluster bootstrap: cluster on composition id (parity) or (p,axis,skew) (group)
    cells = {}
    for r in recs:
        if "cid" in r:
            k = ("cid", r["cid"])
        else:
            k = (r.get("p"), r.get("axis"), r.get("skew"))
        cells.setdefault(k, []).append({"cond": r["conditioning"], "cov": r["coverage"], "onset": r["onset_c"]})
    lo1, hi1, med1 = cluster_bootstrap_partial(cells, "cond", "onset", "cov")
    lo2, hi2, med2 = cluster_bootstrap_partial(cells, "cov", "onset", "cond")
    print(f"\n=== cluster-bootstrap 95% CI (over {len(cells)} subset cells) ===")
    print(f"  conditioning|coverage : median={med1:+.3f}  CI=[{lo1:+.3f}, {hi1:+.3f}]")
    print(f"  coverage|conditioning : median={med2:+.3f}  CI=[{lo2:+.3f}, {hi2:+.3f}]")

    # within-token axis (coverage ~fixed): does conditioning alone move onset? (group task only)
    tok = [r for r in recs if r.get("axis") == "token"]
    if tok:
        tc = np.array([r["conditioning"] for r in tok])
        to = np.array([r["onset_c"] for r in tok])
        rt = spearmanr(tc, to)
        print(f"\n=== WITHIN token axis (coverage held ~max): conditioning vs onset ===")
        print(f"  rho={rt.statistic:+.3f}  p={rt.pvalue:.2g}  n={len(tok)}  "
              f"cov range {np.array([r['coverage'] for r in tok]).min():.4f}..{np.array([r['coverage'] for r in tok]).max():.4f}")

    print(f"\n=== VERDICT ===")
    if ps_cond < -0.1 and lo1 < 0 and hi1 < 0 and abs(ps_cond) > abs(ps_cov):
        print("  CONDITIONING survives controlling for coverage, coverage does NOT -> title 'Conditioning, Not Coverage' DEFENSIBLE.")
    elif ps_cov < -0.1 and hi2 < 0 and abs(ps_cov) > abs(ps_cond):
        print("  COVERAGE survives, conditioning does not -> title must change; pivot needed.")
    else:
        print("  Mixed / underpowered -> inspect CIs; likely reframe to 'conditioning is A control variable'.")

    # ---- Theory test: onset ~ a + b/(conditioning + lambda) on GROKKED runs only ----
    lam = 1e-2  # weight_decay used in parity config
    grok = [r for r in recs if r["event"] == 1]
    if len(grok) >= 5:
        gc = np.array([r["conditioning"] for r in grok])
        go = np.array([r["onset_c"] for r in grok])
        x = 1.0 / (gc + lam)
        # linear fit onset = a + b*x
        A = np.c_[np.ones_like(x), x]
        beta, *_ = np.linalg.lstsq(A, go, rcond=None)
        pred = A @ beta
        ss_res = np.sum((go - pred) ** 2); ss_tot = np.sum((go - go.mean()) ** 2)
        r2 = 1 - ss_res / max(ss_tot, 1e-12)
        rho_lin, p_lin = spearmanr(x, go)
        print(f"\n=== THEORY TEST (Prop.1): onset ~ a + b/(conditioning+lambda), grokked runs only ===")
        print(f"  n_grok={len(grok)}  a={beta[0]:.0f}  b={beta[1]:.4f} (theory: b>0)  R^2={r2:.3f}")
        print(f"  Spearman(1/(cond+lam), onset) = {rho_lin:+.3f} (p={p_lin:.2g})  [theory: positive]")
    else:
        print(f"\n=== THEORY TEST skipped: only {len(grok)} grokked runs ===")


if __name__ == "__main__":
    main()
