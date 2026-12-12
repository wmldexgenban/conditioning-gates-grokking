"""Upper-edge transfer test on held-out moduli {47, 53}.

Same protocol as _flip_band_validation.py, but on moduli that were held out of every
calibration and every earlier flip analysis. The frozen dev bundle (moduli {23,29,31})
predicts the upper band edge lambda_hi = Excite / Cap_cal; we score its censoring-aware
ordinal agreement against the OBSERVED upper edge read off the GPU flip runs. No GPU here,
no recalibration: this is a deterministic offline read of results/heldout_p{47,53}.

The upper-edge agreement criterion and development calibration are fixed before
the held-out evaluation.
"""
import json, os
import numpy as np
from scipy.stats import spearmanr

from src.experiment_utils import build_dataset_from_config, maybe_load_calibration
from src.group_tasks import sample_composition_subset
from src.score import spectral_excitation, calibrated_capacity, capacity_shape

SKEWS = [0.0, 0.375, 0.4375, 0.5]
LAMBDAS = [0.1, 0.3, 1.0, 3.0, 10.0]
BUNDLE = "results/main_dev/fig00_calibration/calibration_bundle.json"


def observed_band(cf):
    def get(l):
        for k, v in cf.items():
            if abs(float(k) - l) < 1e-9:
                return v
        return 0.0
    lams = sorted(float(k) for k in cf)
    b = [l for l in lams if get(l) >= 0.5]
    return (min(b), max(b)) if b else (None, None)


def predicted_upper_edge(ds, bundle):
    exc = spectral_excitation(ds)
    cap = calibrated_capacity(capacity_shape(ds), lam=1.0, calibration_bundle=bundle)
    return exc / max(cap, 1e-9), exc, cap


def censored_ordinal_agreement_edges(pred, obs):
    agree = tot = 0
    for i in range(len(pred)):
        for j in range(i + 1, len(pred)):
            if obs[i] is None or obs[j] is None or obs[i] == obs[j]:
                continue
            tot += 1
            agree += int((pred[i] < pred[j]) == (obs[i] < obs[j]))
    return agree, tot


def main():
    out = {"skews": SKEWS, "lambdas": LAMBDAS, "bundle": BUNDLE, "per_modulus": {}}
    moduli = [(47, "results/heldout_p47"), (53, "results/heldout_p53")]
    all_pred, all_obs = [], []
    for p, path in moduli:
        config = {"task": {"family": "cyclic", "modulus": p, "train_fraction": 0.5},
                  "analysis": {"calibration_bundle": BUNDLE}}
        full = build_dataset_from_config(config)
        bundle = maybe_load_calibration(config)
        ts = int(len(full) * 0.5)
        d = json.load(open(f"{path}/fig09_flip_point/fig09_flip_point.json"))
        rows, preds, obs_hi, obs_lo = [], [], [], []
        for comp, summ in zip([{"axis": "output", "skew": s} for s in SKEWS], d["summaries"]):
            ds = sample_composition_subset(full, size=ts, seed=0, composition=comp)
            pred_hi, exc, cap = predicted_upper_edge(ds, bundle)
            lo, hi = observed_band(summ["critical_fraction_by_lambda"])
            rows.append({"skew": comp["skew"], "excite": exc, "cap": cap,
                         "pred_upper": pred_hi, "obs_upper": hi, "obs_lower": lo,
                         "critical_fraction": summ["critical_fraction_by_lambda"]})
            preds.append(pred_hi); obs_hi.append(hi); obs_lo.append(lo)
        agree, tot = censored_ordinal_agreement_edges(preds, obs_hi)
        comp_pred = [pr for pr, o in zip(preds, obs_hi) if o is not None]
        comp_obs = [o for o in obs_hi if o is not None]
        rho = spearmanr(comp_pred, comp_obs).statistic if len(set(comp_obs)) > 1 else float("nan")
        out["per_modulus"][str(p)] = {
            "is_dev": False, "rows": rows,
            "upper_edge_ordinal_agreement": agree / max(tot, 1),
            "upper_edge_agreeing_pairs": agree, "upper_edge_total_pairs": tot,
            "upper_edge_spearman": rho, "lower_edge_observed": obs_lo,
        }
        all_pred += comp_pred; all_obs += comp_obs
        print(f"p{p} (BLIND held-out): upper-edge ordinal agreement "
              f"{agree}/{tot}={agree/max(tot,1):.2f}  Spearman={rho:+.3f}  "
              f"obs_upper={obs_hi}  obs_lower={obs_lo}  pred_upper={[round(x,2) for x in preds]}")

    agree, tot = censored_ordinal_agreement_edges(all_pred, all_obs)
    rho_all = spearmanr(all_pred, all_obs).statistic if len(set(all_obs)) > 1 else float("nan")
    out["pooled"] = {"upper_edge_ordinal_agreement": agree / max(tot, 1),
                     "agreeing_pairs": agree, "total_pairs": tot,
                     "spearman": rho_all, "n_comparable": len(all_obs)}
    print(f"\nPOOLED across BLIND {{47,53}}: upper-edge ordinal agreement "
          f"{agree}/{tot}={agree/max(tot,1):.2f}  Spearman={rho_all:+.3f}  (pre-registered bar 0.75)")

    print("\nLower-edge flat-in-skew check (memorization suppression, not predicted by g):")
    for p, _ in moduli:
        lo = out["per_modulus"][str(p)]["lower_edge_observed"]
        vals = [x for x in lo if x is not None]
        print(f"  p{p}: lower edges {lo} -> {'FLAT' if len(set(vals))<=1 else 'varies'}")

    os.makedirs("results/flip_band", exist_ok=True)
    json.dump(out, open("results/flip_band/flip_band_blind_4753.json", "w"), indent=2)
    print("\nWrote results/flip_band/flip_band_blind_4753.json")


if __name__ == "__main__":
    main()
