from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment_utils import build_dataset_from_config, build_training_config, finalize_figure, load_config, maybe_load_calibration, resolve_seed_axes, result_dir, save_payload
from src.flip_point import compare_flip_order, scan_lambda_grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tier2.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = result_dir(config, "fig09_flip_point")
    full_dataset = build_dataset_from_config(config)
    calibration_bundle = maybe_load_calibration(config)
    train_size = int(len(full_dataset) * config["task"]["train_fraction"])
    subset_seeds, init_seeds = resolve_seed_axes(config)
    summaries = []
    for composition in config["analysis"]["compositions"]:
        summaries.append(
            scan_lambda_grid(
                full_dataset,
                train_size=train_size,
                lambdas=config["analysis"]["lambdas"],
                subset_seeds=subset_seeds,
                init_seeds=init_seeds,
                trainer_config=build_training_config(config),
                composition=composition,
                onset_threshold=config["analysis"]["onset_threshold"],
                onset_window=config["analysis"]["onset_window"],
                calibration_bundle=calibration_bundle,
            )
        )
        save_payload(
            output_dir,
            "fig09_flip_point.partial",
            {
                "completed_compositions": [summary.composition for summary in summaries],
                "summaries": [summary.to_dict() for summary in summaries],
            },
        )
    comparison = compare_flip_order(summaries)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(comparison["predicted"], comparison["observed"])
    for summary in summaries:
        ax.annotate(summary.composition, (summary.predicted_lambda_star, summary.observed_lambda_star))
    ax.set_xlabel("Predicted lambda*")
    ax.set_ylabel("Observed lambda*")
    ax.set_title("Flip-point prediction")
    finalize_figure(fig, output_dir / "fig09_flip_point.png")
    save_payload(output_dir, "fig09_flip_point", {"summaries": [summary.to_dict() for summary in summaries], "comparison": comparison})


if __name__ == "__main__":
    main()
