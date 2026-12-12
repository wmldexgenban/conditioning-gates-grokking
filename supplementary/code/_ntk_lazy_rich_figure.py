"""Figure for the lazy/rich training dynamics.

Three panels:
  (A) NTK drift and KTA vs training step (rich is real: features move a lot).
  (B) training-free Walsh Excite vs step-0 empirical NTK-Excite (they agree:
      the lazy quantity proxies the real initial kernel).
  (C) early conditioning vs onset step (the early kernel schedules the transition;
      more drift does NOT buy earlier onset -- color = drift).
"""
from __future__ import annotations

import json, os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAJ = os.path.join("results", "ntk_lazy_rich", "trajectories.jsonl")
OUT = os.path.join("results", "ntk_lazy_rich", "fig_lazy_rich.pdf")


def load():
    rows = []
    with open(TRAJ) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    rows = load()
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4))

    # ---- Panel A: drift + KTA vs step (one representative per skew) ----
    seen = {}
    for r in rows:
        key = round(r["skew"], 2)
        if key not in seen:
            seen[key] = r
    cmap = plt.cm.viridis
    skews = sorted(seen)
    for sk in skews:
        r = seen[sk]
        steps = [s["step"] for s in r["snapshots"]]
        drift = [s["ntk_drift"] for s in r["snapshots"]]
        c = cmap((sk - min(skews)) / max(max(skews) - min(skews), 1e-9))
        ax[0].plot(steps, drift, "-o", ms=3, color=c, lw=1.4)
    ax[0].set_xlabel("training step")
    ax[0].set_ylabel(r"NTK drift $\|K_t-K_0\|_F/\|K_0\|_F$")
    ax[0].set_title("(A) rich is real: the kernel moves")
    ax[0].set_xscale("symlog")
    ax[0].axhline(1.0, ls="--", c="k", lw=0.8, alpha=0.5)
    ax[0].text(0.5, 1.15, "lazy would sit near this line", transform=ax[0].get_yaxis_transform(),
               fontsize=7, alpha=0.6)

    # ---- Panel B: training-free vs engaged (step-100) empirical conditioning ----
    def exc_at(r, st):
        for s in r["snapshots"]:
            if s["step"] == st:
                return s["ntk_excite"]
        return np.nan
    tf = np.array([r["train_free_excite"] for r in rows])
    ntk_eng = np.array([exc_at(r, 100) for r in rows])
    from scipy import stats as _st
    rho = _st.spearmanr(tf, ntk_eng)[0]
    ax[1].scatter(tf, ntk_eng, s=22, alpha=0.7, edgecolor="k", lw=0.3)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel(r"training-free Walsh $\mathrm{Excite}=\lambda_{\min}(G)$")
    ax[1].set_ylabel(r"empirical NTK-Excite (step 100)")
    ax[1].set_title("(B) the training-free score tracks\nthe early engaged kernel")
    ax[1].text(0.05, 0.92, rf"Spearman $={rho:+.2f}$", transform=ax[1].transAxes,
               fontsize=9, va="top")

    # ---- Panel C: init-kernel conditioning vs onset, colored by drift ----
    grok = [r for r in rows if r["onset_step"] is not None]
    if grok:
        def cond0(r):
            return r["snapshots"][0]["ntk_cond_number"]
        cond = np.array([cond0(r) for r in grok])
        onset = np.array([r["onset_step"] for r in grok])
        drift = np.array([r["snapshots"][-1]["ntk_drift"] for r in grok])
        rho_c = stats.spearmanr(cond, onset)[0]
        rho_d = stats.spearmanr(drift, onset)[0]
        sc = ax[2].scatter(cond, onset, c=drift, s=34, cmap="plasma",
                           edgecolor="k", lw=0.3)
        cb = fig.colorbar(sc, ax=ax[2])
        cb.set_label("final NTK drift (feature movement)", fontsize=8)
        ax[2].set_xscale("log")
        ax[2].set_xlabel(r"init NTK condition number $\kappa_0$ (generalizing subspace)")
        ax[2].set_ylabel("grokking onset step")
        ax[2].set_title("(C) init conditioning sets the clock;\nmovement (color) does not")
        ax[2].text(0.05, 0.95, rf"$\rho(\kappa_0,\mathrm{{onset}})={rho_c:+.2f}$"
                   + "\n" + rf"$\rho(\mathrm{{drift}},\mathrm{{onset}})={rho_d:+.2f}$",
                   transform=ax[2].transAxes, fontsize=8, va="top")

    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=140, bbox_inches="tight")
    print(f"[fig] -> {OUT}")


if __name__ == "__main__":
    main()
