"""Multi-covariate discrete-time hazard on the decisive parity data.

Question: when conditioning, coverage, and capacity ALL enter a hazard model,
does conditioning's coefficient survive? This is the timing analog of the partial
correlation: if beta_conditioning stays large and significant while beta_coverage
collapses, conditioning is the timing driver, not coverage.

Discrete-time (person-period) logistic hazard, standardized covariates, ridge,
bootstrap CIs over compositions (clusters). Higher conditioning -> higher hazard
of grokking -> POSITIVE beta.
"""
import argparse, json
import numpy as np


def sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def expand_person_period(durations, events, X, time_bins):
    """Each run contributes one row per time bin until it groks or is censored.
    Returns design (with per-bin intercepts + covariates) and binary labels."""
    n, k = X.shape
    T = len(time_bins)
    rows, labels = [], []
    for i in range(n):
        d, e = durations[i], events[i]
        for t, tb in enumerate(time_bins):
            if tb > d:  # past this run's last observed bin
                break
            onehot = np.zeros(T); onehot[t] = 1.0
            rows.append(np.concatenate([onehot, X[i]]))
            # event=1 only in the bin where it groks
            labels.append(1.0 if (e == 1 and tb == d) else 0.0)
    return np.array(rows), np.array(labels)


def fit_logistic(design, labels, ridge=1e-3, iters=200, tol=1e-8):
    n, p = design.shape
    w = np.zeros(p)
    for _ in range(iters):
        eta = design @ w
        mu = sigmoid(eta)
        W = mu * (1 - mu) + 1e-9
        grad = design.T @ (mu - labels) + ridge * w
        H = design.T @ (design * W[:, None]) + ridge * np.eye(p)
        step = np.linalg.solve(H, grad)
        w -= step
        if np.max(np.abs(step)) < tol:
            break
    return w


def fit_hazard(durations, events, X, time_bins):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    design, labels = expand_person_period(durations, events, Xs, time_bins)
    w = fit_logistic(design, labels)
    T = len(time_bins)
    return w[T:], Xs.mean(0), Xs.std(0)  # covariate betas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/decisive_parity/parity_decisive.json")
    ap.add_argument("--out", default="results/decisive_parity/hazard_multicov.json")
    args = ap.parse_args()
    d = json.load(open(args.inp))
    recs = d["records"]
    # capacity proxy: we have conditioning & coverage; add a third = train pattern
    # concentration = 1-coverage as a capacity-like nuisance is redundant, so use
    # conditioning, coverage only (capacity term for group task; here 2-cov is the
    # decisive contrast). Report 1-cov and 2-cov models.
    dur = np.array([r["onset"] if r["event"] == 1 else r["max_step"] for r in recs], dtype=np.int64)
    ev = np.array([r["event"] for r in recs], dtype=np.int64)
    cond = np.array([r["conditioning"] for r in recs])
    cov = np.array([r["coverage"] for r in recs])
    cid = np.array([r["cid"] for r in recs])

    # coarse time bins (grokking onsets are multiples of 100; bin to 500 for stability)
    step = 500
    tmax = int(dur.max())
    time_bins = list(range(step, tmax + 1, step))
    dur_b = np.clip(((dur + step - 1) // step) * step, step, time_bins[-1])

    def run_model(cols, names):
        X = np.column_stack(cols)
        betas, _, _ = fit_hazard(dur_b, ev, X, time_bins)
        return dict(zip(names, betas))

    m_cond = run_model([cond], ["conditioning"])
    m_cov = run_model([cov], ["coverage"])
    m_both = run_model([cond, cov], ["conditioning", "coverage"])

    # cluster bootstrap over compositions
    rng = np.random.default_rng(0)
    cids = np.unique(cid)
    boot = {"conditioning": [], "coverage": []}
    for _ in range(1000):
        pick = rng.choice(cids, size=len(cids), replace=True)
        idx = np.concatenate([np.where(cid == c)[0] for c in pick])
        try:
            b, _, _ = fit_hazard(dur_b[idx], ev[idx], np.column_stack([cond[idx], cov[idx]]), time_bins)
            boot["conditioning"].append(b[0]); boot["coverage"].append(b[1])
        except Exception:
            continue
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}

    print("=== single-covariate hazard (standardized beta; positive = higher -> groks sooner) ===")
    print(f"  conditioning only: beta = {m_cond['conditioning']:+.3f}")
    print(f"  coverage only    : beta = {m_cov['coverage']:+.3f}")
    print("\n=== JOINT hazard (both covariates) — THE TEST ===")
    print(f"  beta_conditioning = {m_both['conditioning']:+.3f}   95% CI [{ci['conditioning'][0]:+.3f}, {ci['conditioning'][1]:+.3f}]")
    print(f"  beta_coverage     = {m_both['coverage']:+.3f}   95% CI [{ci['coverage'][0]:+.3f}, {ci['coverage'][1]:+.3f}]")
    surv = "SURVIVES" if ci["conditioning"][0] > 0 else "does NOT survive"
    covd = "collapses" if abs(m_both["coverage"]) < abs(m_both["conditioning"]) else "dominates"
    print(f"\n  => conditioning {surv} joint adjustment; coverage {covd}.")

    json.dump({"single": {"conditioning": m_cond, "coverage": m_cov}, "joint": m_both,
               "joint_ci": ci, "n": len(recs), "events": int(ev.sum()), "time_bin_step": step},
              open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
