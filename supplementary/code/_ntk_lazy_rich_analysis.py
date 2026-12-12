"""Analysis for the lazy/rich training dynamics.

Reads results/ntk_lazy_rich/trajectories.jsonl and reports the two-part answer.

PART 1 -- rich is real (concede):
  * NTK drift(end) distribution (should be >> 1) and KTA rise (end vs init).
  * The anti-lazy control: onset does NOT get faster with more drift. If anything
    the hardest comps drift most and grok slowest -> richness magnitude is not the
    onset driver.

PART 2 -- the early kernel schedules the transition (redirect):
  * early empirical NTK-Excite (step 0 and a small early step) vs the training-free
    Walsh Excite: Spearman + Pearson on log scale (they should be near-identical).
  * early NTK-Excite (and training-free Excite) vs onset step among grokking runs:
    Spearman (negative -> larger early conditioning => earlier onset).
  * partial correlation onset ~ early-NTK-excite | drift(end): survives, showing
    it is the conditioning not the drift that ranks onset.
"""
from __future__ import annotations

import json, os
import numpy as np
from scipy import stats

TRAJ = os.path.join("results", "ntk_lazy_rich", "trajectories.jsonl")
OUT = os.path.join("results", "ntk_lazy_rich", "analysis.json")


def load():
    rows = []
    with open(TRAJ) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def snap_at(rec, step):
    for s in rec["snapshots"]:
        if s["step"] == step:
            return s
    return None


def partial_spearman(x, y, z):
    """Spearman partial corr of x,y controlling z, via rank-residuals."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]
        coef, *_ = np.linalg.lstsq(b1, a, rcond=None)
        return a - b1 @ coef
    ex, ey = resid(rx, rz), resid(ry, rz)
    r, p = stats.pearsonr(ex, ey)
    return float(r), float(p)


def main():
    rows = load()
    print(f"[analysis] {len(rows)} trajectories")

    drift_end = np.array([r["snapshots"][-1]["ntk_drift"] for r in rows])
    kta_init = np.array([r["snapshots"][0]["kta"] for r in rows])
    kta_end = np.array([r["snapshots"][-1]["kta"] for r in rows])
    tf_excite = np.array([r["train_free_excite"] for r in rows])
    ntk_exc0 = np.array([r["snapshots"][0]["ntk_excite"] for r in rows])
    # a small early step (25 if present else the 2nd checkpoint)
    early_step = 25
    ntk_exc_early = np.array([(snap_at(r, early_step) or r["snapshots"][1])["ntk_excite"] for r in rows])
    onset = np.array([r["onset_step"] if r["onset_step"] is not None else np.nan for r in rows])
    grok = ~np.isnan(onset)

    out = {}

    # ---- PART 1: rich is real ----
    out["part1_rich_is_real"] = {
        "ntk_drift_end_median": float(np.median(drift_end)),
        "ntk_drift_end_min": float(drift_end.min()),
        "ntk_drift_end_max": float(drift_end.max()),
        "kta_init_median": float(np.median(kta_init)),
        "kta_end_median": float(np.median(kta_end)),
        "kta_rise_factor_median": float(np.median(kta_end / np.maximum(kta_init, 1e-9))),
        "note": "drift >> 1 and KTA rises => features move; the network is not lazy.",
    }
    # anti-lazy control: among grokkers, does more drift => earlier onset? (expect NO)
    if grok.sum() >= 4:
        rho_drift_onset, p_drift = stats.spearmanr(drift_end[grok], onset[grok])
        out["part1_rich_is_real"]["spearman_drift_vs_onset_grokkers"] = float(rho_drift_onset)
        out["part1_rich_is_real"]["p_drift_vs_onset"] = float(p_drift)
        out["part1_rich_is_real"]["interpretation_drift"] = (
            "positive or ~0 => more feature movement does NOT buy earlier grokking; "
            "richness magnitude is not the onset driver."
        )

    # ---- PART 2: early kernel = training-free quantity, and it schedules onset ----
    # (a) early empirical NTK-Excite tracks training-free Walsh Excite
    lx, ly = np.log(np.maximum(tf_excite, 1e-9)), np.log(np.maximum(ntk_exc0, 1e-9))
    rho_tf_ntk, p_tf = stats.spearmanr(tf_excite, ntk_exc0)
    r_log, _ = stats.pearsonr(lx, ly)
    out["part2_early_kernel"] = {
        "spearman_trainfree_vs_ntk_excite_step0": float(rho_tf_ntk),
        "pearson_log_trainfree_vs_ntk_excite_step0": float(r_log),
        "note": "training-free Walsh Excite proxies the real step-0 empirical NTK conditioning.",
    }

    # (b) early conditioning ranks onset among grokkers
    if grok.sum() >= 4:
        rho_tf_onset, p1 = stats.spearmanr(tf_excite[grok], onset[grok])
        rho_ntk_onset, p2 = stats.spearmanr(ntk_exc_early[grok], onset[grok])
        out["part2_early_kernel"]["spearman_trainfree_excite_vs_onset"] = float(rho_tf_onset)
        out["part2_early_kernel"]["p_trainfree_onset"] = float(p1)
        out["part2_early_kernel"]["spearman_early_ntk_excite_vs_onset"] = float(rho_ntk_onset)
        out["part2_early_kernel"]["p_early_ntk_onset"] = float(p2)
        # (c) partial: onset ~ early-ntk-excite controlling drift(end)
        pr, pp = partial_spearman(ntk_exc_early[grok], onset[grok], drift_end[grok])
        out["part2_early_kernel"]["partial_spearman_onset_earlyexcite_given_drift"] = pr
        out["part2_early_kernel"]["p_partial"] = pp
        out["part2_early_kernel"]["interpretation"] = (
            "negative onset~excite (earlier grok when better conditioned) that SURVIVES "
            "controlling drift => it is early conditioning, not feature-movement magnitude, "
            "that sets the clock."
        )
    out["n_total"] = len(rows)
    out["n_grok"] = int(grok.sum())

    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"[analysis] -> {OUT}")


if __name__ == "__main__":
    main()
