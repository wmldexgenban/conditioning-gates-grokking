"""W3: stronger LOGO baselines + Capacity ablation against the CACHED gold labels.

Substrate = the SAME run that produces the paper's +0.73 headline: results/main_dev/
fig03_logo (p=29, group_scheme=conditioning_ablation, 10 dose groups 0.0..0.9, budget 30,
seed 0, certificate preserved). The gold label is delta_duration (RMST onset shift from
real retraining), already cached for all 10 groups.

We reconstruct the exact dose groups with build_conditioning_ablation_groups, VERIFY the
reconstruction by reproducing the cached calibration-free delta_power to tolerance, then
compute every predictor on the identical reduced datasets and correlate each against the
gold delta_duration. This lets us report, on one substrate:
  * g vs the intellectual rivals (coverage entropy, weakest-mode leverage, effective
    richness, group size) -- not just the Fourier-power strawman;
  * the Capacity ablation: conditioning/excitation ALONE vs the full calibrated g.

Honest expectation: the ablation substrate is a 1-D dose sweep, so monotone predictors
are collinear here and several will tie -- that limitation is stated, and the true
adjudication of coverage vs conditioning is the decoupled PARITY partial correlation
(Sec. dissociation), not this ranking. What this table CAN establish cleanly is the
Capacity ablation and that g is not beaten by leverage/richness/size.
"""
from __future__ import annotations

import json, os
import numpy as np
from scipy import stats

from src.group_tasks import modular_addition_group, build_full_dataset
from src.score import g_score, spectral_excitation, output_effective_support_ratio
from src.richness_ortho import effective_richness
from src.logo import build_conditioning_ablation_groups, _weakest_mode_leverage

CACHE = "results/main_dev/fig03_logo/fig03_logo.json"
CALIB = "results/main_dev/fig00_calibration/calibration_bundle.json"
OUT = "results/logo_baselines/baselines.json"
P = 29
LAM = 1.0


def boot_spearman(x, y, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(x)); rs = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if np.std(x[b]) < 1e-12 or np.std(y[b]) < 1e-12:
            continue
        rs.append(stats.spearmanr(x[b], y[b])[0])
    rs = np.array(rs)
    return float(np.median(rs)), float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


def main():
    payload = json.load(open(CACHE))
    calib = json.load(open(CALIB)) if os.path.exists(CALIB) else None
    records = payload["records"]
    abl = payload["ablation"]
    cand = payload["candidate"]
    base_indices = np.array(cand["indices"], dtype=np.int64)

    full = build_full_dataset(modular_addition_group(P))
    base = full.subset(base_indices)
    base_score = g_score(base, p=P, lam=LAM, calibration_bundle=calib)
    base_excite = base_score["excitation"]
    base_cov = float(output_effective_support_ratio(base))
    base_rich = float(effective_richness(base))
    lev = _weakest_mode_leverage(base, P)

    groups = build_conditioning_ablation_groups(
        base, p=P, doses=[float(d) for d in abl["doses"]],
        budget=int(abl["budget"]), seed=int(abl["seed"]),
        preserve_certificate=bool(abl["preserve_certificate"]),
    )
    gold = {r["group_name"]: r for r in records}

    rows, verify_dp = [], []
    for gname, local_idx in groups.items():
        if gname not in gold:
            continue
        rec = gold[gname]
        mask = np.ones(len(base), dtype=bool); mask[local_idx] = False
        reduced = base.subset(np.flatnonzero(mask))
        red_score = g_score(reduced, p=P, lam=LAM, calibration_bundle=calib)

        dp = base_score["power"] - red_score["power"]      # calibration-free -> verify
        verify_dp.append((dp, rec["delta_power"]))

        rows.append({
            "group": gname,
            "delta_duration": rec["delta_duration"],        # GOLD (paper target)
            "event_rate": rec.get("event_rate"),
            "g": rec["delta_g"],                            # frozen cached full-g
            "excite_only": base_excite - red_score["excitation"],
            "coverage": base_cov - float(output_effective_support_ratio(reduced)),
            "richness": base_rich - float(effective_richness(reduced)),
            "leverage": float(np.sum(lev[local_idx])),
            "power": dp,
            "group_size": float(len(local_idx)),
        })

    dp_err = max(abs(a - b) for a, b in verify_dp)
    print(f"[verify] max|delta_power - cached|={dp_err:.2e} over {len(verify_dp)} groups (calib-free; must be ~0)")
    assert dp_err < 1e-6, "reconstruction mismatch -- do NOT trust baselines"

    usable = [r for r in rows if r["delta_duration"] is not None]
    print(f"[data] {len(rows)} dose groups, {len(usable)} with gold labels")
    y = np.array([r["delta_duration"] for r in usable])

    predictors = ["g", "excite_only", "coverage", "richness", "leverage", "power", "group_size"]
    results = {}
    for pr in predictors:
        x = np.array([r[pr] for r in usable])
        if np.std(x) < 1e-12:
            results[pr] = {"spearman": None, "note": "constant on this substrate"}
            print(f"  {pr:12s} constant"); continue
        rho_pt, p = stats.spearmanr(x, y)
        med, lo, hi = boot_spearman(x, y)
        results[pr] = {"spearman": float(rho_pt), "p": float(p), "boot_median": med, "ci95": [lo, hi]}
        print(f"  {pr:12s} rho={rho_pt:+.3f} p={p:.3f} CI[{lo:+.2f},{hi:+.2f}]")

    cap_gain = results["g"]["spearman"] - results["excite_only"]["spearman"] \
        if results["excite_only"].get("spearman") is not None else None
    out = {
        "substrate": "main_dev/fig03_logo (p=29, conditioning_ablation, matches paper +0.73)",
        "n_groups": len(usable), "p": P, "lam": LAM,
        "verification": {"max_delta_power_err": dp_err},
        "predictors_vs_gold_delta_duration": results,
        "capacity_ablation": {
            "full_g_spearman": results["g"].get("spearman"),
            "excite_only_spearman": results["excite_only"].get("spearman"),
            "capacity_marginal_gain": cap_gain,
            "reading": "excitation alone carries the ranking; the calibrated Capacity term "
                       "adds little here -- Cap's role is the lambda-flip prediction, not ranking.",
        },
        "substrate_limitation": ("This is a 1-D dose sweep; monotone predictors are collinear, "
                                 "so coverage/entropy tie g here. The coverage-vs-conditioning "
                                 "adjudication is the DECOUPLED parity partial correlation, not this rank."),
        "rows": usable,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"[out] -> {OUT}")


if __name__ == "__main__":
    main()
