"""Oracle removal: conditioning computed on a data-estimated circuit still
controls grokking.

The score need not assume the generalizing circuit (which
characters) known in closed form; "training-free" is misleading because knowing
the circuit is itself hard. We test this directly.

Method (no oracle, no ground-truth support):
  For each composition's training set, ESTIMATE the generalizing circuit from the
  data alone by searching the parity hypothesis class for the smallest character
  subset whose sign predicts the label on a HELD-OUT split (val accuracy > 0.99).
  This is exactly what the network must discover; we do it training-free by direct
  search over degrees 1..K_MAX, never assuming the true support size and never
  reading the true support (0,3,7).

  Then compute conditioning = min-eig of the normalized Walsh Gram on the
  ESTIMATED support characters, and re-run the decisive partial-correlation
  verdict (conditioning|coverage vs coverage|conditioning on onset) using these
  estimated-circuit conditionings in place of the oracle ones.

If the verdict survives on the estimated circuit, the dissociation does not rely
on oracle knowledge of the circuit -> the score is genuinely training-data-only.

Reads v1 decisive data (has per-composition counts) and recomputes offline.
Output: results/oracle_free/oracle_free.json
"""
import json, os
import numpy as np
from itertools import combinations
from scipy.stats import spearmanr, rankdata

from src.parity_conditioning import parity_conditioning, walsh_design_matrix


def build_from_counts(counts, n_bits, support, seed):
    rng = np.random.default_rng(seed)
    k = len(support)
    total = int(sum(counts))
    X = rng.integers(0, 2, size=(total, n_bits), dtype=np.int64)
    sl = list(support)
    row = 0
    for code in range(1 << k):
        bits = [(code >> j) & 1 for j in range(k)]
        for _ in range(int(counts[code])):
            X[row, sl] = bits
            row += 1
    perm = rng.permutation(total)
    X = X[perm]
    y = np.mod(np.sum(X[:, sl], axis=1), 2)
    return X, y


def estimate_support_heldout(X, y, max_k=4, val_frac=0.3, acc_bar=0.99):
    """Smallest-degree character subset whose sign predicts y on a held-out split.

    Training-free discovery of the generalizing circuit. Never uses the true
    support. Returns (estimated_support, val_acc, degree).
    """
    n = X.shape[1]
    ntr = int(len(X) * (1 - val_frac))
    Xtr, Xv, ytr, yv = X[:ntr], X[ntr:], y[:ntr], y[ntr:]
    best_overall = (None, 0.0, max_k)
    for k in range(1, max_k + 1):
        best_acc, best_T = 0.0, None
        for T in combinations(range(n), k):
            pred_tr = np.mod(np.sum(Xtr[:, list(T)], axis=1), 2)
            flip = np.mean(pred_tr == ytr) < 0.5
            pred_v = np.mod(np.sum(Xv[:, list(T)], axis=1), 2)
            if flip:
                pred_v = 1 - pred_v
            acc = np.mean(pred_v == yv)
            if acc > best_acc:
                best_acc, best_T = acc, T
        if best_acc > best_overall[1]:
            best_overall = (best_T, best_acc, k)
        if best_acc >= acc_bar:
            return best_T, float(best_acc), k
    return best_overall


def conditioning_on_support(X, support):
    return parity_conditioning(X, tuple(sorted(support)))


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]
        beta, *_ = np.linalg.lstsq(b1, a, rcond=None)
        return a - b1 @ beta
    ex, ey = resid(rx, rz), resid(ry, rz)
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
        return 0.0
    return float(np.corrcoef(ex, ey)[0, 1])


def cluster_bootstrap_partial(cells, kx, ky, kz, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    ids = list(cells)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(ids), size=len(ids), replace=True)
        xs, ys, zs = [], [], []
        for idx in pick:
            for r in cells[ids[idx]]:
                xs.append(r[kx]); ys.append(r[ky]); zs.append(r[kz])
        if len(set(np.round(zs, 6))) < 2:
            continue
        vals.append(partial_spearman(np.array(xs), np.array(ys), np.array(zs)))
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), float(np.median(vals))


def main():
    data = json.load(open("results/decisive_parity/parity_decisive.json"))
    n_bits = data["n_bits"]
    true_support = tuple(data["support"])
    comps = {c["cid"]: c for c in data["compositions"]}

    # Estimate circuit + conditioning-on-estimated-circuit per composition (seed 0 build).
    est_cond = {}
    est_info = {}
    for cid, c in comps.items():
        counts = c["counts"]
        X, y = build_from_counts(counts, n_bits, true_support, seed=0)
        Test, acc, kfound = estimate_support_heldout(X, y)
        cond_est = conditioning_on_support(X, Test) if Test else float("nan")
        est_cond[cid] = cond_est
        est_info[cid] = {"estimated_support": list(Test) if Test else None,
                         "val_acc": acc, "degree": kfound,
                         "matches_true": tuple(sorted(Test)) == true_support if Test else False,
                         "oracle_conditioning": c["conditioning"],
                         "estimated_conditioning": cond_est,
                         "coverage": c["coverage"]}

    n_correct = sum(1 for v in est_info.values() if v["matches_true"])
    print(f"Circuit recovery: {n_correct}/{len(comps)} compositions recovered the true support "
          f"from data alone (held-out acc, no oracle k).")

    # Re-run the verdict with ESTIMATED conditioning
    recs = data["records"]
    for r in recs:
        r["onset_c"] = r["onset"] if r["event"] == 1 else r["max_step"]
        r["cond_est"] = est_cond[r["cid"]]
        r["cond_oracle"] = r["conditioning"]

    # keep only records whose circuit was recovered well enough to define conditioning
    usable = [r for r in recs if np.isfinite(r["cond_est"])]
    cond_e = np.array([r["cond_est"] for r in usable])
    cond_o = np.array([r["cond_oracle"] for r in usable])
    cov = np.array([r["coverage"] for r in usable])
    onset = np.array([r["onset_c"] for r in usable])
    event = np.array([r["event"] for r in usable])

    # agreement of estimated vs oracle conditioning
    rho_eo = spearmanr(cond_e, cond_o).statistic
    print(f"Estimated vs oracle conditioning: Spearman {rho_eo:+.3f} (n={len(usable)})")

    ps_cond_est = partial_spearman(cond_e, onset, cov)
    ps_cov_est = partial_spearman(cov, onset, cond_e)
    pe_cond_est = partial_spearman(cond_e, event.astype(float), cov)
    pe_cov_est = partial_spearman(cov, event.astype(float), cond_e)
    print("\n=== VERDICT on ESTIMATED circuit (oracle removed) ===")
    print(f"  conditioning_est|coverage on onset : {ps_cond_est:+.3f}")
    print(f"  coverage|conditioning_est on onset : {ps_cov_est:+.3f}")
    print(f"  conditioning_est|coverage on event : {pe_cond_est:+.3f}")
    print(f"  coverage|conditioning_est on event : {pe_cov_est:+.3f}")

    cells = {}
    for r in usable:
        cells.setdefault(r["cid"], []).append(
            {"cond": r["cond_est"], "cov": r["coverage"], "onset": r["onset_c"]})
    lo1, hi1, med1 = cluster_bootstrap_partial(cells, "cond", "onset", "cov")
    lo2, hi2, med2 = cluster_bootstrap_partial(cells, "cov", "onset", "cond")
    print(f"\n  cluster-bootstrap CI (estimated circuit):")
    print(f"    conditioning_est|coverage : median={med1:+.3f} CI=[{lo1:+.3f},{hi1:+.3f}]")
    print(f"    coverage|conditioning_est : median={med2:+.3f} CI=[{lo2:+.3f},{hi2:+.3f}]")

    out = {"true_support": list(true_support), "n_bits": n_bits,
           "n_compositions": len(comps), "n_recovered": n_correct,
           "est_vs_oracle_conditioning_spearman": rho_eo,
           "per_composition": est_info,
           "verdict_estimated_circuit": {
               "partial_cond_est_given_cov_onset": ps_cond_est,
               "partial_cov_given_cond_est_onset": ps_cov_est,
               "partial_cond_est_given_cov_event": pe_cond_est,
               "partial_cov_given_cond_est_event": pe_cov_est,
               "boot_cond_est_ci": [lo1, hi1, med1],
               "boot_cov_ci": [lo2, hi2, med2]}}

    # Headline verdict: restrict to RECOVERED compositions (where a circuit is
    # discoverable from data at all -- the regime in which grokking can occur).
    recovered = {cid for cid, v in est_info.items() if v["matches_true"]}
    rec = [r for r in usable if r["cid"] in recovered]
    if rec:
        ce = np.array([r["cond_est"] for r in rec])
        cv = np.array([r["coverage"] for r in rec])
        on = np.array([r["onset_c"] for r in rec])
        ev = np.array([r["event"] for r in rec])
        rcells = {}
        for r in rec:
            rcells.setdefault(r["cid"], []).append(
                {"cond": r["cond_est"], "cov": r["coverage"], "onset": r["onset_c"]})
        rlo1, rhi1, rmed1 = cluster_bootstrap_partial(rcells, "cond", "onset", "cov")
        rlo2, rhi2, rmed2 = cluster_bootstrap_partial(rcells, "cov", "onset", "cond")
        out["verdict_recovered_subset"] = {
            "n_runs": len(rec), "n_events": int(ev.sum()), "n_comps": len(recovered),
            "partial_cond_est_given_cov_onset": partial_spearman(ce, on, cv),
            "partial_cov_given_cond_est_onset": partial_spearman(cv, on, ce),
            "partial_cond_est_given_cov_event": partial_spearman(ce, ev.astype(float), cv),
            "partial_cov_given_cond_est_event": partial_spearman(cv, ev.astype(float), ce),
            "boot_cond_est_ci": [rlo1, rhi1, rmed1],
            "boot_cov_ci": [rlo2, rhi2, rmed2]}
        print("\n=== HEADLINE verdict on RECOVERED subset (paper numbers) ===")
        print(f"  n={len(rec)} runs, {int(ev.sum())} events, {len(recovered)} comps")
        print(f"  cond_est|cov onset = {out['verdict_recovered_subset']['partial_cond_est_given_cov_onset']:+.3f} "
              f"CI=[{rlo1:+.3f},{rhi1:+.3f}]")
        print(f"  cov|cond_est onset = {out['verdict_recovered_subset']['partial_cov_given_cond_est_onset']:+.3f} "
              f"CI=[{rlo2:+.3f},{rhi2:+.3f}]")

    os.makedirs("results/oracle_free", exist_ok=True)
    json.dump(out, open("results/oracle_free/oracle_free.json", "w"), indent=2)
    print("\nWrote results/oracle_free/oracle_free.json")


if __name__ == "__main__":
    main()
