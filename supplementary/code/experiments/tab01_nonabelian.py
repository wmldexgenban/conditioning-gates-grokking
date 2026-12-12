from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment_utils import (
    build_training_config,
    load_config,
    maybe_load_calibration,
    resolve_group_regime,
    resolve_seed_axes,
    result_dir,
    save_payload,
)
from src.group_tasks import build_full_dataset, dihedral_group, sample_training_subset, symmetric_group_3
from src.onset import detect_onset
from src.score import g_score
from src.stats_utils import kaplan_meier_median, restricted_mean_survival_time
from src.train_grok import train_model


def evaluate(group, config, calibration_bundle=None):
    full_dataset = build_full_dataset(group)
    regime = resolve_group_regime(
        config,
        group.name,
        default_train_fraction=float(
            config["analysis"].get("nonabelian_train_fraction", config["task"]["train_fraction"])
        ),
        default_lambda=float(config["analysis"].get("nonabelian_lambda", config["analysis"]["lambda"])),
        default_steps=int(config["analysis"].get("nonabelian_steps", config["training"]["steps"])),
    )
    train_fraction = float(regime["train_fraction"])
    train_size = int(len(full_dataset) * train_fraction)
    lam = float(regime["lambda"])
    steps = int(regime["steps"])
    subset_seeds, init_seeds = resolve_seed_axes(config)
    per_seed = []
    for subset_seed in subset_seeds:
        train_dataset = sample_training_subset(full_dataset, train_size, seed=subset_seed, strategy="uniform")
        mask = np.ones(len(full_dataset), dtype=bool)
        mask[train_dataset.indices] = False
        test_dataset = full_dataset.subset(np.flatnonzero(mask))
        score = g_score(train_dataset, p=group.order, lam=lam, calibration_bundle=calibration_bundle)
        for init_seed in init_seeds:
            trainer_config = build_training_config(config, weight_decay=lam, seed=init_seed, steps=steps)
            _, history = train_model(
                train_dataset,
                test_dataset=test_dataset,
                config=trainer_config,
                early_stop_onset_threshold=config["analysis"]["onset_threshold"],
                early_stop_onset_window=config["analysis"]["onset_window"],
            )
            onset = detect_onset(history.eval_steps, history.test_acc, threshold=config["analysis"]["onset_threshold"], window=config["analysis"]["onset_window"])
            per_seed.append(
                {
                    "subset_seed": subset_seed,
                    "init_seed": init_seed,
                    "g": score["g"],
                    "lambda_star": score["lambda_star"],
                    "onset": onset.onset_step,
                    "duration": onset.max_step if onset.censored or onset.onset_step is None else onset.onset_step,
                    "event": 0 if onset.censored else 1,
                    "censored": onset.censored,
                    "steps_run": history.eval_steps[-1],
                    "max_train_acc": float(max(history.train_acc)),
                    "final_train_acc": float(history.train_acc[-1]),
                    "max_test_acc": float(max(history.test_acc)),
                    "final_test_acc": float(history.test_acc[-1]),
                }
            )
    return {
        "group": group.name,
        "order": group.order,
        "is_abelian": group.is_abelian,
        "train_fraction": train_fraction,
        "lambda": lam,
        "step_budget": steps,
        "g_mean": float(np.mean([row["g"] for row in per_seed])),
        "lambda_star_mean": float(np.mean([row["lambda_star"] for row in per_seed])),
        "rmst": restricted_mean_survival_time(
            [row["duration"] for row in per_seed],
            [row["event"] for row in per_seed],
            tau=steps,
        ),
        "km_median": kaplan_meier_median(
            [row["duration"] for row in per_seed],
            [row["event"] for row in per_seed],
        ),
        "event_rate": float(np.mean([row["event"] for row in per_seed])),
        "censored_rate": float(np.mean([1.0 if row["censored"] else 0.0 for row in per_seed])),
        "max_test_acc_mean": float(np.mean([row["max_test_acc"] for row in per_seed])),
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/generalization.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = result_dir(config, "tab01_nonabelian")
    calibration_bundle = maybe_load_calibration(config)
    rows = [evaluate(symmetric_group_3(), config, calibration_bundle=calibration_bundle), evaluate(dihedral_group(4), config, calibration_bundle=calibration_bundle)]
    csv_path = output_dir / "tab01_nonabelian.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    save_payload(output_dir, "tab01_nonabelian", {"rows": rows})


if __name__ == "__main__":
    main()
