from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment_utils import finalize_figure, load_config, result_dir, save_payload
from src.hazard import fit_discrete_time_hazard, simulate_hazard_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tier2.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = result_dir(config, "fig07_sbc")
    time_bins = [50, 100, 150, 200, 250]
    baseline_logits = [-2.5, -2.0, -1.7, -1.4, -1.1]
    beta_target = 0.8
    recovered = []
    for seed in range(24):
        durations, events, g_values = simulate_hazard_dataset(64, time_bins, baseline_logits, beta_target, seed=seed)
        fit = fit_discrete_time_hazard(durations, events, g_values)
        recovered.append(fit.beta_g)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(recovered, bins=10, alpha=0.8)
    ax.axvline(beta_target, color="tab:red", linestyle="--", label="Target beta")
    ax.set_title("Simulation-based calibration")
    ax.set_xlabel("Recovered beta_g")
    ax.set_ylabel("Count")
    ax.legend()
    finalize_figure(fig, output_dir / "fig07_sbc.png")
    save_payload(
        output_dir,
        "fig07_sbc",
        {
            "target_beta": beta_target,
            "mean_recovered_beta": float(np.mean(recovered)),
            "std_recovered_beta": float(np.std(recovered)),
            "recovered": recovered,
        },
    )


if __name__ == "__main__":
    main()
