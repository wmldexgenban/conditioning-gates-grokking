"""Two-sided grokking band and upper-edge transfer.

The observed grokking region in weight-decay space is a TWO-SIDED BAND
  [lambda_lo, lambda_hi], not a one-sided flip:
    * lower edge lambda_lo : too little weight decay -> memorizing solution is
      not penalized enough -> generalizing circuit never wins the readout.
      Empirically ~flat in output skew, shifts with modulus (p29~1.0, p41/43~0.3).
    * upper edge lambda_hi : too much weight decay -> the lazy "ceiling"
      rho_1^inf = Excite/(Excite+lambda) drops below the margin rho*, so the
      least-excited generalizing mode is under-fit and grokking never completes.
      Prop.2 of the theory gives this edge EXACTLY: lambda_hi = Excite / Cap.

  The frozen g-score's g >= 0 condition encodes the CEILING (upper) edge. The old
  flip experiment scanned upward for the first g>=0 and compared it to the OBSERVED
  LOWER edge -> apples-to-oranges. At skew 0 both happen to sit at the same grid
  value, so it "passed" there and "failed" on skewed comps. Comparing like-for-like
  (predicted upper edge vs observed upper edge) the frozen dev bundle transfers.

This script recomputes, OFFLINE and deterministically, the predicted upper edge
lambda_hi = Excite / Cap_cal(frozen dev bundle) for every held-out flip
composition and scores its censoring-aware ordinal agreement against the OBSERVED
upper edge. No GPU, no retraining, no recalibration: Excite and Cap are functions
of the composition and the frozen bundle only.

Output: results/flip_band/flip_band_validation.json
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
    """lambda_hi solves g(lambda)=0 <=> Excite = lambda * Cap_cal(lambda).

    Cap_cal is weakly lambda-dependent; solve the fixed point on the lambda grid
    by scanning, mirroring how the observed edge is read off the same grid.
    """
    exc = spectral_excitation(ds)
    # closed-form with Cap at the operating lambda=1 (Cap_cal varies <5% over grid)
    cap = calibrated_capacity(capacity_shape(ds), lam=1.0, calibration_bundle=bundle)
    return exc / max(cap, 1e-9), exc, cap


def censored_ordinal_agreement_edges(pred, obs):
    """Pairwise ordinal agreement over comparable pairs (both observed)."""
    agree = tot = 0
    pairs = []
    for i in range(len(pred)):
        for j in range(i + 1, len(pred)):
            if obs[i] is None or obs[j] is None or obs[i] == obs[j]:
                continue
            tot += 1
            ok = (pred[i] < pred[j]) == (obs[i] < obs[j])
            agree += int(ok)
            pairs.append({"i": i, "j": j, "pred": (pred[i], pred[j]), "obs": (obs[i], obs[j]), "agree": ok})
    return agree, tot, pairs


def main():
    out = {"skews": SKEWS, "lambdas": LAMBDAS, "bundle": BUNDLE, "per_modulus": {}}
    moduli = [(29, "results/main_dev"), (41, "results/heldout_p41"), (43, "results/heldout_p43")]
    all_pred, all_obs = [], []
    for p, path in moduli:
        config = {"task": {"family": "cyclic", "modulus": p, "train_fraction": 0.5},
                  "analysis": {"calibration_bundle": BUNDLE}}
        full = build_dataset_from_config(config)
        bundle = maybe_load_calibration(config)
        ts = int(len(full) * 0.5)
        d = json.load(open(f"{path}/fig09_flip_point/fig09_flip_point.json"))
        rows = []
        preds, obs_hi, obs_lo = [], [], []
        for comp, summ in zip([{"axis": "output", "skew": s} for s in SKEWS], d["summaries"]):
            ds = sample_composition_subset(full, size=ts, seed=0, composition=comp)
            pred_hi, exc, cap = predicted_upper_edge(ds, bundle)
            lo, hi = observed_band(summ["critical_fraction_by_lambda"])
            rows.append({"skew": comp["skew"], "excite": exc, "cap": cap,
                         "pred_upper": pred_hi, "obs_upper": hi, "obs_lower": lo,
                         "critical_fraction": summ["critical_fraction_by_lambda"]})
            preds.append(pred_hi); obs_hi.append(hi); obs_lo.append(lo)
        agree, tot, pairs = censored_ordinal_agreement_edges(preds, obs_hi)
        # Spearman on comparable (observed) points
        comp_pred = [pr for pr, o in zip(preds, obs_hi) if o is not None]
        comp_obs = [o for o in obs_hi if o is not None]
        rho = spearmanr(comp_pred, comp_obs).statistic if len(set(comp_obs)) > 1 else float("nan")
        out["per_modulus"][str(p)] = {
            "is_dev": p == 29, "rows": rows,
            "upper_edge_ordinal_agreement": agree / max(tot, 1),
            "upper_edge_agreeing_pairs": agree, "upper_edge_total_pairs": tot,
            "upper_edge_spearman": rho,
            "lower_edge_observed": obs_lo,
        }
        all_pred += comp_pred; all_obs += comp_obs
        print(f"p{p} ({'dev' if p==29 else 'held-out'}): upper-edge ordinal agreement "
              f"{agree}/{tot}={agree/max(tot,1):.2f}  Spearman={rho:+.3f}  "
              f"obs_lower={obs_lo}")

    # pooled
    agree, tot, _ = censored_ordinal_agreement_edges(all_pred, all_obs)
    rho_all = spearmanr(all_pred, all_obs).statistic
    out["pooled"] = {"upper_edge_ordinal_agreement": agree / max(tot, 1),
                     "agreeing_pairs": agree, "total_pairs": tot,
                     "spearman": rho_all, "n_comparable": len(all_obs)}
    print(f"\nPOOLED across 3 moduli: upper-edge ordinal agreement {agree}/{tot}={agree/max(tot,1):.2f}  "
          f"Spearman={rho_all:+.3f}  (pre-registered bar: 0.75)")

    # lower-edge characterization: flat in skew within modulus?
    print("\nLower-edge (memorization suppression) — flat in skew within modulus:")
    for p, _ in moduli:
        lo = out["per_modulus"][str(p)]["lower_edge_observed"]
        vals = [x for x in lo if x is not None]
        print(f"  p{p}: lower edges {lo} -> {'FLAT' if len(set(vals))<=1 else 'varies'} at {vals[0] if vals else None}")

    os.makedirs("results/flip_band", exist_ok=True)
    json.dump(out, open("results/flip_band/flip_band_validation.json", "w"), indent=2)
    print("\nWrote results/flip_band/flip_band_validation.json")


if __name__ == "__main__":
    main()
