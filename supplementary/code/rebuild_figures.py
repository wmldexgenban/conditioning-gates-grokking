"""Rebuild publication figures from frozen result files.

This script is deliberately render-only: it never trains a model or changes a
reported statistic.  The output dimensions and typography are chosen for the
AAAI single-column (3.25 in) and double-column (6.85 in) widths used by main.tex.
Both vector PDF and high-resolution PNG copies are written to paper/figures.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "outputs"
RESULTS = ROOT / "data"

BLUE = "#1f77b4"
ORANGE = "#e67e22"
RED = "#c83e4d"
GREEN = "#238b45"
PURPLE = "#7b5aa6"
GRAY = "#777777"


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.4,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def finish(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)


def clean(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#dddddd", linewidth=0.5, alpha=0.8)
        ax.set_axisbelow(True)


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)

    def residual(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        design = np.c_[np.ones_like(b), b]
        beta, *_ = np.linalg.lstsq(design, a, rcond=None)
        return a - design @ beta

    ex, ey = residual(rx, rz), residual(ry, rz)
    return float(np.corrcoef(ex, ey)[0, 1])


def teaser() -> None:
    curves = read_json(RESULTS / "parity_teaser" / "teaser_curves.json")
    plane = read_json(RESULTS / "decisive_parity_v2" / "parity_decisive_v2.json")
    arms = {arm["label"]: arm for arm in curves["arms"]}
    low, high = arms["low"], arms["high"]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(3.25, 1.72))
    for arm, color in ((high, BLUE), (low, RED)):
        values = []
        for curve in arm["curves"]:
            values.append(curve["test_acc"])
        values = np.asarray(values, dtype=float)
        median = np.median(values, axis=0)
        lo, hi = np.quantile(values, [0.1, 0.9], axis=0)
        ax_l.fill_between(curve["steps"], lo, hi, color=color, alpha=0.14, linewidth=0)
        ax_l.plot(
            arm["curves"][0]["steps"],
            median,
            color=color,
            lw=1.8,
        )
    ax_l.axhline(0.95, ls="--", color=GRAY, lw=0.65)
    ax_l.text(0.98, 0.955, "grok threshold", transform=ax_l.transAxes,
              ha="right", va="bottom", fontsize=5.6, color=GRAY)
    ax_l.text(0.98, 0.82, f"high: {sum(high['events'])}/{len(high['events'])} grok",
              transform=ax_l.transAxes, ha="right", va="center", color=BLUE,
              fontsize=6.1, fontweight="bold")
    ax_l.text(0.98, 0.62, f"low: {sum(low['events'])}/{len(low['events'])} grok",
              transform=ax_l.transAxes, ha="right", va="center", color=RED,
              fontsize=6.1, fontweight="bold")
    ax_l.set_xlabel("step")
    ax_l.set_ylabel("test accuracy")
    ax_l.set_ylim(0.35, 1.02)
    ax_l.set_title(
        f"same coverage; {high['conditioning'] / low['conditioning']:.0f}$\\times$\nconditioning",
        pad=2,
        fontsize=7.0,
    )
    clean(ax_l, None)

    grouped: dict[str, list[int]] = defaultdict(list)
    for record in plane["records"]:
        grouped[record["cid"]].append(record["event"])
    coverage = np.asarray([item["coverage"] for item in plane["compositions"]])
    conditioning = np.asarray([item["conditioning"] for item in plane["compositions"]])
    rate = np.asarray([np.mean(grouped[item["cid"]]) for item in plane["compositions"]])
    scatter = ax_r.scatter(
        coverage,
        conditioning,
        c=rate,
        cmap="RdYlBu",
        vmin=0,
        vmax=1,
        s=18,
        edgecolor="black",
        linewidth=0.25,
    )
    ax_r.axhline(0.02, ls="--", color=GRAY, lw=0.7)
    ax_r.text(0.97, 0.19, "conditioning gate", transform=ax_r.transAxes,
              ha="right", va="center", fontsize=5.7, color=GRAY)
    ax_r.set_yscale("log")
    ax_r.set_xlabel("coverage")
    ax_r.set_ylabel(r"conditioning $\lambda_{\min}$")
    ax_r.set_title("vertical separation by conditioning", pad=2, fontsize=7.0)
    colorbar = fig.colorbar(scatter, ax=ax_r, fraction=0.045, pad=0.025)
    colorbar.set_label("grok rate", fontsize=6.4)
    colorbar.ax.tick_params(labelsize=5.8)
    clean(ax_r, None)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.22, top=0.79, wspace=0.58)
    finish(fig, "fig01_teaser")


def decisive() -> None:
    data = read_json(RESULTS / "decisive_parity_v2" / "parity_decisive_v2.json")
    records = data["records"]
    conditioning = np.asarray([r["conditioning"] for r in records])
    coverage = np.asarray([r["coverage"] for r in records])
    onset = np.asarray([r["onset"] if r["event"] else r["max_step"] for r in records])

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(6.85, 2.02),
                                             gridspec_kw={"width_ratios": [1.05, 1.05, 0.9]})
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[record["cid"]].append(record)
    a_cov = np.asarray([np.mean([r["coverage"] for r in group]) for group in grouped.values()])
    a_cond = np.asarray([np.mean([r["conditioning"] for r in group]) for group in grouped.values()])
    a_rate = np.asarray([np.mean([r["event"] for r in group]) for group in grouped.values()])
    scatter = ax_a.scatter(
        a_cov,
        a_cond,
        c=a_rate,
        cmap="RdYlBu",
        vmin=0,
        vmax=1,
        s=28,
        edgecolor="black",
        linewidth=0.3,
    )
    ax_a.axhline(0.02, ls="--", color=GRAY, lw=0.8)
    ax_a.set_yscale("log")
    ax_a.set_xlabel("coverage")
    ax_a.set_ylabel(r"conditioning $\lambda_{\min}$")
    ax_a.set_title("(A) Vertical separation")
    colorbar = fig.colorbar(scatter, ax=ax_a, fraction=0.05, pad=0.03)
    colorbar.set_label("grok rate")
    clean(ax_a, None)

    grokked = [r for r in records if r["event"]]
    grok_cond = np.asarray([r["conditioning"] for r in grokked])
    grok_onset = np.asarray([r["onset"] for r in grokked], dtype=float)
    # The decisive parity runs use weight decay lambda=1e-2.
    # Keep the plotted transform numerically identical to the tested theory.
    parity_lambda = 1e-2
    x = 1.0 / (grok_cond + parity_lambda)
    rho = float(spearmanr(x, grok_onset).statistic)
    ax_b.scatter(x, grok_onset, s=9, color=BLUE, alpha=0.22, edgecolor="none")
    edges = np.quantile(x, np.linspace(0, 1, 9))
    edges[-1] += 1e-9
    bin_x, bin_y, bin_error = [], [], []
    for index in range(8):
        mask = (x >= edges[index]) & (x < edges[index + 1])
        if mask.sum() >= 3:
            bin_x.append(x[mask].mean())
            bin_y.append(grok_onset[mask].mean())
            bin_error.append(grok_onset[mask].std(ddof=1) / np.sqrt(mask.sum()))
    ax_b.errorbar(
        bin_x,
        bin_y,
        yerr=bin_error,
        fmt="o-",
        color=RED,
        ms=4,
        lw=1.4,
        capsize=2,
        label="binned mean $\\pm$ SEM",
    )
    ax_b.set_xlabel(r"$1/(\lambda_{\min}+0.01)$")
    ax_b.set_ylabel("onset step", labelpad=1)
    ax_b.set_title(f"(B) Slow modes fire later\n$\\rho={rho:+.2f}$; $n={len(grokked)}$")
    ax_b.legend(frameon=False, loc="upper left", fontsize=5.9, handlelength=1.2)
    clean(ax_b, "both")

    marginal_cond = float(spearmanr(conditioning, onset).statistic)
    partial_cond = partial_spearman(conditioning, onset, coverage)
    marginal_cov = float(spearmanr(coverage, onset).statistic)
    partial_cov = partial_spearman(coverage, onset, conditioning)
    marginal = np.asarray([marginal_cond, marginal_cov])
    partial = np.asarray([partial_cond, partial_cov])
    y = np.arange(2)
    ax_c.hlines(y, partial, marginal, color=[BLUE, ORANGE], lw=3.0, alpha=0.5)
    ax_c.scatter(marginal, y, color=[BLUE, ORANGE], s=28, zorder=3, label="marginal")
    ax_c.scatter(partial, y, facecolor="white", edgecolor=[BLUE, ORANGE],
                 s=28, linewidth=1.2, zorder=4, label="adjusted")
    ax_c.axvline(0, color="black", lw=0.7)
    ax_c.set_yticks(y, ["conditioning", "coverage"])
    ax_c.set_xlim(-0.72, 0.15)
    ax_c.set_xlabel("correlation with onset")
    ax_c.set_title("(C) Adjusting for the other variable")
    for yy, m, p in zip(y, marginal, partial):
        label_y = yy - 0.18 if yy > 0 else yy + 0.18
        va = "top" if yy > 0 else "bottom"
        ax_c.text(m - 0.02, label_y, f"{m:+.2f}", ha="right", va=va, fontsize=6.1)
        ax_c.text(p + 0.02, label_y, f"{p:+.2f}", ha="left", va=va, fontsize=6.1)
    ax_c.text(0.03, 0.05, "filled = marginal   open = adjusted",
              transform=ax_c.transAxes, fontsize=5.5, color=GRAY,
              ha="left", va="bottom")
    clean(ax_c, "x")
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.24, top=0.81, wspace=0.52)
    finish(fig, "fig_decisive")


def parity_causal() -> None:
    data = read_json(RESULTS / "parity_dose_response" / "dose_response_merged.json")
    records, doses = data["records"], data["doses"]
    rows = []
    for dose in doses:
        group = [r for r in records if r["dose"] == dose["dose"]]
        grokked = [r["onset"] for r in group if r["event"]]
        rows.append(
            {
                "conditioning": dose["conditioning"],
                "coverage": dose["coverage"],
                "event_rate": np.mean([r["event"] for r in group]),
                "grokked": grokked,
                "censored": sum(1 for r in group if not r["event"]),
            }
        )
    cond = np.asarray([row["conditioning"] for row in rows])
    event_rate = np.asarray([row["event_rate"] for row in rows])
    coverage = np.asarray([row["coverage"] for row in rows])
    ceiling = data["steps"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(3.25, 1.78))
    for row in rows:
        c = row["conditioning"]
        if row["grokked"]:
            ax_a.scatter([c] * len(row["grokked"]), row["grokked"], s=8, color=BLUE, alpha=0.38)
            ax_a.scatter([c], [np.median(row["grokked"])], marker="_", s=52, color="#0b2e6b", lw=1.8)
        if row["censored"]:
            ax_a.scatter(
                [c] * row["censored"],
                [ceiling * 1.02] * row["censored"],
                marker="^",
                s=13,
                color=RED,
                alpha=0.65,
            )
    ax_a.axhline(ceiling, ls=":", color=GRAY, lw=0.7)
    ax_a.text(0.98, 0.96, "▲ = censored", transform=ax_a.transAxes,
              color=RED, fontsize=5.8, ha="right", va="top")
    ax_a.set_xlabel("conditioning $\\lambda_{\\min}$\n(high $\\rightarrow$ low)", fontsize=6.6)
    ax_a.set_ylabel("grok onset")
    ax_a.set_yscale("symlog", linthresh=100)
    ax_a.set_ylim(80, ceiling * 1.08)
    ax_a.invert_xaxis()
    ax_a.set_title("onset is delayed as conditioning drains", pad=2, fontsize=7.0)
    clean(ax_a, "y")

    ax_b.plot(cond, event_rate, "o-", color=PURPLE, ms=3.3, lw=1.5)
    ax_b.axvline(0.02, ls="--", color=GRAY, lw=0.7)
    ax_b.text(0.03, 0.90, r"boundary $\lambda_{\min}\approx0.02$",
              transform=ax_b.transAxes, color=GRAY, fontsize=5.5,
              va="top", ha="left", bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.2))
    ax_b.set_xlabel("conditioning $\\lambda_{\\min}$\n(high $\\rightarrow$ low)", fontsize=6.6)
    ax_b.set_ylabel("grok rate")
    ax_b.set_ylim(-0.05, 1.05)
    ax_b.invert_xaxis()
    ax_b.set_title(f"grok rate at pinned coverage\n{coverage.min():.2f}--{coverage.max():.2f}", pad=2, fontsize=7.0)
    clean(ax_b, "y")
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.30, top=0.79, wspace=0.55)
    finish(fig, "fig_parity_causal")


def capstone() -> None:
    data = read_json(RESULTS / "capstone_v3" / "capstone_v3.json")
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in data["records"]:
        grouped[record["cid"]].append(record)
    conditioning = np.asarray([group[0]["conditioning"] for group in grouped.values()])
    coverage = np.asarray([group[0]["coverage"] for group in grouped.values()])
    grok_rate = np.asarray([np.mean([r["event"] for r in group]) for group in grouped.values()])
    coverage_precondition = 0.72
    # Separation threshold measured on the core (cov >= precondition): the gap
    # between the highest-conditioning composition that never groks and the
    # lowest-conditioning one that groks in at least one seed.
    core = coverage >= coverage_precondition
    gate = float(
        np.sqrt(
            conditioning[core][grok_rate[core] == 0].max()
            * conditioning[core][grok_rate[core] > 0].min()
        )
    )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.85, 1.55))
    scatter = ax_a.scatter(
        coverage,
        conditioning,
        c=grok_rate,
        cmap="RdYlBu",
        vmin=0,
        vmax=1,
        s=50,
        edgecolor="black",
        linewidth=0.35,
        zorder=3,
    )
    ax_a.axhline(gate, color=BLUE, ls="--", lw=1.2)
    ax_a.axvline(
        coverage_precondition,
        color=PURPLE,
        ls=":",
        lw=1.2,
    )
    ax_a.axvspan(coverage_precondition, coverage.max() * 1.01, color=GREEN, alpha=0.045, zorder=0)
    ax_a.axhspan(gate, conditioning.max() * 1.1, color=GREEN, alpha=0.045, zorder=0)
    ax_a.set_yscale("log")
    ax_a.text(0.98, 0.92, "above precondition", transform=ax_a.transAxes,
              ha="right", va="top", color=GREEN, fontsize=6.0, fontweight="bold")
    ax_a.text(0.98, 0.08, "below precondition", transform=ax_a.transAxes,
              ha="right", va="bottom", color=PURPLE, fontsize=6.0)
    ax_a.text(0.03, 0.08, fr"coverage gate $\approx {coverage_precondition:.2f}$",
              transform=ax_a.transAxes, ha="left", va="bottom", color=PURPLE, fontsize=5.7)
    ax_a.text(0.03, 0.92, fr"conditioning gate $\approx {gate:.3f}$",
              transform=ax_a.transAxes, ha="left", va="top", color=BLUE, fontsize=5.7)
    ax_a.set_xlabel("coverage")
    ax_a.set_ylabel(r"conditioning $\lambda_{\min}$")
    ax_a.set_title("(A) Two gates in the composition plane")
    colorbar = fig.colorbar(scatter, ax=ax_a, fraction=0.045, pad=0.025)
    colorbar.set_label("grok rate", fontsize=6.4)
    colorbar.ax.tick_params(labelsize=5.8)
    clean(ax_a, None)

    mask = coverage >= coverage_precondition
    order = np.argsort(conditioning[mask])
    x, y = conditioning[mask][order], grok_rate[mask][order]
    rho = float(spearmanr(conditioning[mask], grok_rate[mask]).statistic)
    ax_b.plot(x, y, color="#b8b8b8", lw=0.8, zorder=1)
    ax_b.scatter(
        x,
        y,
        c=y,
        cmap="RdYlBu",
        vmin=0,
        vmax=1,
        s=50,
        edgecolor="black",
        linewidth=0.35,
        zorder=2,
    )
    ax_b.axvline(gate, color=BLUE, ls="--", lw=1.2)
    ax_b.set_xscale("log")
    ax_b.set_xlabel(r"conditioning $\lambda_{\min}$")
    ax_b.set_ylabel("grok rate")
    ax_b.set_ylim(-0.05, 1.05)
    ax_b.text(0.98, 0.10, fr"threshold $\approx {gate:.3f}$",
              transform=ax_b.transAxes, ha="right", va="bottom", color=BLUE, fontsize=5.8)
    ax_b.set_title(f"(B) Above the coverage gate, conditioning orders grokking\n$\\rho={rho:+.2f}$")
    clean(ax_b, "y")
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.23, top=0.80, wspace=0.34)
    finish(fig, "fig_capstone")


def ranking() -> None:
    data = read_json(RESULTS / "main_dev" / "fig04_t1_ranking" / "fig04_t1_ranking.json")
    summary = data["summary"]
    values = np.asarray([summary["rank_g"], summary["rank_power"]])
    lower = np.asarray(
        [summary["bootstrap"]["predictor_1"]["lower"], summary["bootstrap"]["predictor_2"]["lower"]]
    )
    upper = np.asarray(
        [summary["bootstrap"]["predictor_1"]["upper"], summary["bootstrap"]["predictor_2"]["upper"]]
    )
    y = np.asarray([1, 0])
    fig, ax = plt.subplots(figsize=(3.25, 1.42))
    ax.axvspan(-1, 0, color=ORANGE, alpha=0.045)
    ax.axvspan(0, 1, color=BLUE, alpha=0.045)
    ax.axvline(0, color=GRAY, lw=0.8)
    for index, (value, lo, hi, color) in enumerate(zip(values, lower, upper, (BLUE, ORANGE))):
        ax.errorbar(
            value,
            y[index],
            xerr=[[value - lo], [hi - value]],
            fmt="o",
            color=color,
            ecolor=color,
            ms=5.5,
            capsize=3,
            lw=1.7,
        )
        ax.text(value, y[index] + 0.22, f"{value:+.2f}  [{lo:+.2f}, {hi:+.2f}]", ha="center", fontsize=7)
    ax.set_yticks(y, [r"$g$ score", "Fourier power"])
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.45, 1.45)
    ax.set_xlabel("Spearman vs. leave-one-group-out criticality")
    ax.set_title("Ranking direction and 95% bootstrap intervals", pad=2)
    clean(ax, "x")
    fig.subplots_adjust(left=0.25, right=0.98, bottom=0.3, top=0.8)
    finish(fig, "fig04_t1_ranking")


def matched_pairs() -> None:
    data = read_json(RESULTS / "main_dev" / "fig02_matched_pairs" / "fig02_matched_pairs.json")
    fig, ax = plt.subplots(figsize=(3.25, 1.75))
    for label, color in (("Pair A", BLUE), ("Pair B", ORANGE)):
        histories = data["replicates"][label]
        values = np.asarray([history["test_acc"] for history in histories], dtype=float)
        steps = np.asarray(histories[0]["eval_steps"])
        median = np.median(values, axis=0)
        lo, hi = np.quantile(values, [0.1, 0.9], axis=0)
        ax.fill_between(steps, lo, hi, color=color, alpha=0.16, linewidth=0)
        ax.plot(steps, median, color=color, lw=1.7, label=label)
        ax.text(steps[-1] * 0.98, median[-1], label, color=color, fontsize=6.2,
                ha="right", va="center", fontweight="bold")
    ax.axhline(0.95, ls="--", color=GRAY, lw=0.65)
    ax.text(0.98, 0.955, "grok threshold", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.6, color=GRAY)
    ax.set_xlabel("step")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0, 1.03)
    ax.set_title("Matched pairs: same certificate, different outcomes", pad=2, fontsize=7.4)
    clean(ax, "y")
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.24, top=0.82)
    finish(fig, "fig02_matched_pairs")


def decomposition() -> None:
    data = read_json(RESULTS / "main_dev" / "fig05_decomp" / "fig05_decomp.json")
    summary = data["summary"]
    labels = ["Coverage", "Conditioning", "Capacity", "Pairwise", "Power baseline offset"]
    values = [
        summary["coverage_margin_contribution"],
        summary["conditioning_margin_contribution"],
        summary["capacity_margin_contribution"],
        summary["pair_margin_contribution"],
        summary["power_baseline_offset"],
    ]
    colors = [PURPLE, BLUE, GREEN, GRAY, ORANGE]
    fig, ax = plt.subplots(figsize=(3.25, 2.05))
    y = np.arange(len(labels))
    bars = ax.barh(y, values, color=colors, height=0.62)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("contribution to the 1.47 ranking margin")
    ax.set_xlim(0, max(values) * 1.2)
    ax.set_title("Margin decomposition", pad=2)
    for bar, value in zip(bars, values):
        ax.text(value + 0.015, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=7)
    clean(ax, "x")
    fig.subplots_adjust(left=0.34, right=0.96, bottom=0.22, top=0.85)
    finish(fig, "fig05_decomp")


def sbc() -> None:
    data = read_json(RESULTS / "fig07_sbc" / "fig07_sbc.json")
    recovered = np.asarray(data["recovered"], dtype=float)
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    ax.hist(recovered, bins=9, color=BLUE, alpha=0.78, edgecolor="white", linewidth=0.5)
    ax.axvline(data["target_beta"], color=RED, ls="--", lw=1.4, label=fr"target $\beta={data['target_beta']:.1f}$")
    ax.axvline(
        data["mean_recovered_beta"],
        color="#17365d",
        lw=1.4,
        label=fr"mean recovered $={data['mean_recovered_beta']:.3f}$",
    )
    ax.set_xlabel(r"recovered $\beta_g$")
    ax.set_ylabel("count")
    ax.set_title("Simulation-based calibration", pad=2)
    ax.legend(frameon=False, loc="upper right")
    clean(ax, "y")
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.25, top=0.84)
    finish(fig, "fig07_sbc")


def flip_band() -> None:
    data = read_json(RESULTS / "flip_band" / "flip_band_validation.json")
    skews = np.asarray(data["skews"], dtype=float)
    moduli = ["29", "41", "43"]
    colors = {"29": GREEN, "41": BLUE, "43": PURPLE}
    markers = {"29": "o", "41": "s", "43": "D"}
    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    for modulus in moduli:
        rows = data["per_modulus"][modulus]["rows"]
        lower = np.asarray([np.nan if row["obs_lower"] is None else row["obs_lower"] for row in rows])
        upper = np.asarray([np.nan if row["obs_upper"] is None else row["obs_upper"] for row in rows])
        predicted = np.asarray([row["pred_upper"] for row in rows])
        valid = np.isfinite(lower) & np.isfinite(upper)
        color = colors[modulus]
        marker = markers[modulus]
        ax.fill_between(skews, lower, upper, where=valid, color=color, alpha=0.055, interpolate=False)
        ax.plot(skews, lower, ls="--", color=color, alpha=0.5, lw=0.9)
        ax.plot(skews, upper, marker=marker, color=color, ms=3.5, lw=1.4)
        ax.plot(
            skews,
            predicted,
            marker=marker,
            markerfacecolor="white",
            markeredgecolor=color,
            ls=":",
            color=color,
            ms=3.5,
            lw=1.15,
        )
        if not valid.all():
            for x_value in skews[~valid]:
                ax.text(x_value, 0.14, "no band", color=RED, fontsize=6.3, ha="center")
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=colors[modulus], marker=markers[modulus], lw=1.3, ms=3.5, label=f"$p={modulus}$")
        for modulus in moduli
    ]
    handles += [
        Line2D([], [], color="black", lw=1.3, label="observed upper"),
        Line2D([], [], color="black", lw=1.1, ls=":", marker="o", markerfacecolor="white", ms=3.2,
               label="predicted upper"),
        Line2D([], [], color="black", lw=0.9, ls="--", alpha=0.6, label="observed lower"),
    ]
    ax.legend(handles=handles, frameon=False, ncol=2, loc="upper right", fontsize=5.8,
              handlelength=1.45, columnspacing=0.75, labelspacing=0.25)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 14)
    ax.set_xlabel("output skew")
    ax.set_ylabel("weight decay")
    ax.set_xticks(skews, [f"{value:g}" for value in skews])
    clean(ax, "y")
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.22, top=0.97)
    finish(fig, "fig09_flip_point")


def logo_multiseed() -> None:
    data = read_json(RESULTS / "logo_multiseed" / "logo_multiseed.json")
    records = data["records"]
    doses = sorted({record["dose"] for record in records})
    means, lower, upper, conditioning = [], [], [], []
    rng = np.random.default_rng(0)
    for dose in doses:
        group = [record for record in records if record["dose"] == dose]
        delays = np.asarray([record["delta_onset"] for record in group], dtype=float)
        bootstrap = np.asarray([np.mean(rng.choice(delays, len(delays), replace=True)) for _ in range(2000)])
        means.append(delays.mean())
        lower.append(np.percentile(bootstrap, 2.5))
        upper.append(np.percentile(bootstrap, 97.5))
        conditioning.append(group[0]["conditioning"])
    means, lower, upper, conditioning = map(np.asarray, (means, lower, upper, conditioning))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(3.25, 1.55))
    ax_a.errorbar(
        doses,
        means,
        yerr=[means - lower, upper - means],
        marker="o",
        color=RED,
        ms=3,
        capsize=2,
        lw=1.2,
    )
    ax_a.set_xlabel(r"ablation dose $\alpha$", fontsize=6.6)
    ax_a.set_ylabel("onset delay", color=RED, fontsize=6.6, labelpad=0)
    ax_a.tick_params(axis="y", labelcolor=RED)
    twin = ax_a.twinx()
    twin.plot(doses, conditioning, marker="s", color=BLUE, ms=2.8, ls="--", lw=1.0)
    twin.set_ylabel("")
    twin.tick_params(axis="y", labelcolor=BLUE, labelsize=6.0, pad=1)
    ax_a.set_title("Draining conditioning", fontsize=7.2, pad=2)
    clean(ax_a, None)

    excite = np.asarray([record["conditioning"] for record in records])
    event = np.asarray([record["event"] for record in records], dtype=bool)
    onset = np.asarray([record["onset"] if record["event"] else record["max_step"] for record in records])
    jitter = np.zeros_like(excite)
    jitter[~event] = rng.uniform(-0.02, 0.02, size=(~event).sum()) * excite[~event]
    ax_b.scatter(excite[event], onset[event], s=8, color=GREEN, alpha=0.55, edgecolor="none", label="grokked")
    ax_b.scatter(
        excite[~event] + jitter[~event],
        onset[~event],
        s=16,
        color=RED,
        marker="x",
        lw=0.9,
        label="censored",
    )
    ax_b.set_xlabel(r"conditioning $\lambda_{\min}$", fontsize=6.5)
    ax_b.set_ylabel("grok onset", fontsize=6.5, labelpad=0)
    ax_b.text(0.02, 0.96, "(B)", transform=ax_b.transAxes, va="top", fontweight="bold", fontsize=7)
    ax_b.legend(frameon=False, loc="upper right", fontsize=5.6, handlelength=1.1)
    clean(ax_b, "y")
    fig.subplots_adjust(left=0.14, right=0.91, bottom=0.30, top=0.88, wspace=0.72)
    finish(fig, "fig_logo_multiseed")


def robustness() -> None:
    data = read_json(RESULTS / "robustness" / "robustness.json")
    settings = data["settings"]
    names = list(settings)
    values = [settings[name]["spearman_cond_onset"] for name in names]
    display = [name.replace("_", " ") for name in names]
    colors = [BLUE if name == "base" else "#8a8a8a" for name in names]
    fig, ax = plt.subplots(figsize=(3.25, 1.65))
    y = np.arange(len(names))
    bars = ax.barh(y, values, color=colors, height=0.66)
    ax.set_yticks(y, display)
    ax.invert_yaxis()
    ax.axvline(-0.3, color=RED, ls="--", lw=0.9)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlim(-1.0, 0.03)
    ax.set_xlabel("Spearman(conditioning, onset)")
    for bar, value in zip(bars, values):
        ax.text(value + 0.02, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=6.7, color="white")
    ax.text(-0.3, -0.38, "threshold", color=RED, fontsize=5.8, ha="center", va="bottom")
    clean(ax, "x")
    fig.subplots_adjust(left=0.27, right=0.98, bottom=0.25, top=0.97)
    finish(fig, "fig_robustness")


def main() -> None:
    teaser()
    decisive()
    parity_causal()
    capstone()
    ranking()
    decomposition()
    sbc()
    flip_band()
    logo_multiseed()
    robustness()
    print(f"Rebuilt publication figures in {FIGURES}")


if __name__ == "__main__":
    main()
