"""Capstone v3 analysis. Because v3's design DECOUPLES coverage and conditioning
(core collinearity +0.12 vs v2's +0.61), the partial Spearman is now a fair primary
statistic here -- the same decisive protocol used on parity. We report:
  (1) partial Spearman cond|cov and cov|cond on the grok event and on onset, with
      cluster-bootstrap CIs (resample compositions), over the decoupled core
      (coverage < 0.90; full-coverage anchors are structurally pinned high-cond and
      are reported separately, not mixed into the decisive test);
  (2) within-matched-coverage Spearman as a leverage-immune robustness check.
"""
import json, sys
import numpy as np
from scipy.stats import spearmanr, rankdata


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]; be, *_ = np.linalg.lstsq(b1, a, rcond=None); return a - b1 @ be
    ex, ey = resid(rx, rz), resid(ry, rz)
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12: return 0.0
    return float(np.corrcoef(ex, ey)[0, 1])


def boot_partial(recs, xk, yk, zk, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    by = {}
    for r in recs:
        by.setdefault(r["cid"], []).append(r)
    cids = list(by)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(cids), size=len(cids), replace=True)
        samp = []
        for i in pick:
            samp.extend(by[cids[i]])
        x = np.array([r[xk] for r in samp], float); y = np.array([r[yk] for r in samp], float)
        z = np.array([r[zk] for r in samp], float)
        if np.std(x) < 1e-12 or np.std(z) < 1e-12:
            continue
        vals.append(partial_spearman(x, y, z))
    v = np.array(vals)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(np.median(v))


def within_cov(recs, key, n_bins=4, min_n=8):
    cond = np.array([r["conditioning"] for r in recs]); cov = np.array([r["coverage"] for r in recs])
    y = np.array([r[key] for r in recs], float)
    qs = np.quantile(cov, np.linspace(0, 1, n_bins + 1))
    rows, wts = [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (cov >= lo) & (cov <= hi)
        if m.sum() < min_n or len(np.unique(cond[m])) < 3 or len(np.unique(y[m])) < 2:
            continue
        rows.append((lo, hi, int(m.sum()), cond[m].max() / max(cond[m].min(), 1e-9),
                     spearmanr(cond[m], y[m]).statistic)); wts.append(int(m.sum()))
    return rows, wts


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/capstone_v3/capstone_v3.json"
    d = json.load(open(path))
    recs = d["records"]
    for r in recs:
        r["onset_c"] = r["onset"] if r["event"] == 1 else r["max_step"]
        r["event_f"] = float(r["event"])
    core = [r for r in recs if r["coverage"] < 0.90]
    anchors = [r for r in recs if r["coverage"] >= 0.90]

    cond = np.array([r["conditioning"] for r in core]); cov = np.array([r["coverage"] for r in core])
    ev = np.array([r["event"] for r in core], float)
    print(f"CORE (cov<0.90): n={len(core)} events={int(ev.sum())} "
          f"collinearity={spearmanr(cond,cov).statistic:+.3f}")
    print(f"full-cov anchors held out: n={len(anchors)} events={sum(r['event'] for r in anchors)}")

    print("\n=== PARTIAL Spearman (PRIMARY — design decouples, same protocol as parity) ===")
    for yk, lbl in [("event_f", "grok event"), ("onset_c", "onset")]:
        cc = boot_partial(core, "conditioning", yk, "coverage")
        vv = boot_partial(core, "coverage", yk, "conditioning")
        p_cc = partial_spearman(cond, np.array([r[yk] for r in core], float), cov)
        p_vv = partial_spearman(cov, np.array([r[yk] for r in core], float), cond)
        print(f"  {lbl:11s}: cond|cov={p_cc:+.3f} CI[{cc[0]:+.3f},{cc[1]:+.3f}]   "
              f"cov|cond={p_vv:+.3f} CI[{vv[0]:+.3f},{vv[1]:+.3f}]")

    print("\n=== WITHIN matched-coverage (robustness, leverage-immune) ===")
    out = {}
    for key, lbl in [("event", "grok event"), ("onset_c", "onset")]:
        rows, wts = within_cov(core, key)
        for lo, hi, n, spread, rho in rows:
            print(f"  {lbl:11s} cov[{lo:.2f},{hi:.2f}] n={n:3d} spread={spread:4.0f}x: rho={rho:+.3f}")
        if rows:
            wm = float(np.average([r[4] for r in rows], weights=wts))
            print(f"  -> weighted within-cov Spearman = {wm:+.3f}")
            out[f"within_{key}"] = wm

    cev = boot_partial(core, "conditioning", "event_f", "coverage")
    vev = boot_partial(core, "coverage", "event_f", "conditioning")
    con = boot_partial(core, "conditioning", "onset_c", "coverage")
    out.update({
        "n_core": len(core), "events_core": int(ev.sum()),
        "collinearity_core": float(spearmanr(cond, cov).statistic),
        "partial_event_cond_cov": partial_spearman(cond, ev, cov),
        "partial_event_cov_cond": partial_spearman(cov, ev, cond),
        "partial_event_cond_cov_ci": [cev[0], cev[1]],
        "partial_event_cov_cond_ci": [vev[0], vev[1]],
        "partial_onset_cond_cov": partial_spearman(cond, np.array([r["onset_c"] for r in core], float), cov),
        "partial_onset_cond_cov_ci": [con[0], con[1]],
        "n_anchor": len(anchors), "events_anchor": int(sum(r["event"] for r in anchors)),
    })
    json.dump(out, open(path.replace(".json", "_analysis.json"), "w"), indent=2)
    print(f"\nwrote {path.replace('.json','_analysis.json')}")


if __name__ == "__main__":
    main()
