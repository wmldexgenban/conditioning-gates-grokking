from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.competition_task import (
    build_competition_bundle,
    build_competition_split,
    evaluate_circuit_preference,
    sample_competition_subset,
)
from src.experiment_utils import build_training_config, finalize_figure, load_config, resolve_seed_axes, result_dir, save_payload
from src.lagged_schedule import circuit_curriculum_report, circuit_selection_report
from src.train_grok import train_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/generalization.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = result_dir(config, "fig11_competition")
    lam = config["analysis"]["competition_lambda"]
    bundle = build_competition_bundle(config["analysis"]["competition_modulus"])
    train_size = int(len(bundle.full_dataset) * config["task"]["train_fraction"])
    competition_split = build_competition_split(
        bundle,
        challenge_size=int(config["analysis"].get("competition_challenge_size", 64)),
        seed=int(config["analysis"].get("competition_challenge_seed", 0)),
    )
    test_dataset = competition_split.challenge_dataset
    test_shortcut = competition_split.challenge_shortcut_labels
    subset_seeds, init_seeds = resolve_seed_axes(config)
    summaries = []
    for composition in config["analysis"]["competition_compositions"]:
        per_seed = []
        for subset_seed in subset_seeds:
            train_dataset = sample_competition_subset(
                bundle,
                size=train_size,
                seed=subset_seed,
                composition=composition,
                eligible_indices=competition_split.eligible_train_indices,
            )
            for init_seed in init_seeds:
                trainer_config = build_training_config(config, weight_decay=lam, seed=init_seed)

                def circuit_evaluator(current_model):
                    preference = evaluate_circuit_preference(current_model, test_dataset, test_shortcut)
                    return {
                        "challenge_true_acc": preference["challenge_true_acc"],
                        "challenge_shortcut_acc": preference["challenge_shortcut_acc"],
                    }

                model, history = train_model(
                    train_dataset,
                    test_dataset=test_dataset,
                    config=trainer_config,
                    extra_evaluator=circuit_evaluator,
                )
                summary = evaluate_circuit_preference(model, test_dataset, test_shortcut)
                summary["subset_seed"] = subset_seed
                summary["init_seed"] = init_seed
                summary["train_shortcut_accuracy"] = train_dataset.metadata["shortcut_training_accuracy"]
                summary["train_disagreement_fraction"] = train_dataset.metadata["shortcut_disagreement_fraction"]
                summary["history"] = history.to_dict()
                summary["lagged_schedule"] = circuit_selection_report(history.to_dict())
                per_seed.append(summary)
        summaries.append(
            {
                "composition": composition,
                "challenge_true_acc_mean": float(np.mean([item["challenge_true_acc"] for item in per_seed])),
                "challenge_true_acc_std": float(np.std([item["challenge_true_acc"] for item in per_seed])),
                "challenge_shortcut_acc_mean": float(np.mean([item["challenge_shortcut_acc"] for item in per_seed])),
                "challenge_shortcut_acc_std": float(np.std([item["challenge_shortcut_acc"] for item in per_seed])),
                "true_circuit_win_rate": float(np.mean([1.0 if item["winner"] == "true_circuit" else 0.0 for item in per_seed])),
                "mean_lag": float(
                    np.mean(
                        [
                            item["lagged_schedule"]["lag"]
                            for item in per_seed
                            if item["lagged_schedule"]["lag"] is not None
                        ]
                    )
                )
                if any(item["lagged_schedule"]["lag"] is not None for item in per_seed)
                else None,
                "selection_identified_rate": float(
                    np.mean([item["lagged_schedule"]["selection_step"] is not None for item in per_seed])
                ),
                "train_shortcut_accuracy": float(np.mean([item["train_shortcut_accuracy"] for item in per_seed])),
                "train_disagreement_fraction": float(np.mean([item["train_disagreement_fraction"] for item in per_seed])),
                "per_seed": per_seed,
            }
        )
    curriculum_rows = []
    curriculum_switch_step = int(config["analysis"]["competition_curriculum_switch_step"])
    for subset_seed in subset_seeds:
        shortcut_dataset = sample_competition_subset(
            bundle,
            size=train_size,
            seed=subset_seed,
            composition="shortcut_strong",
            eligible_indices=competition_split.eligible_train_indices,
        )
        true_dataset = sample_competition_subset(
            bundle,
            size=train_size,
            seed=subset_seed,
            composition="true_strong",
            eligible_indices=competition_split.eligible_train_indices,
        )
        for init_seed in init_seeds:
            trainer_config = build_training_config(config, weight_decay=lam, seed=init_seed)

            def curriculum_evaluator(current_model):
                preference = evaluate_circuit_preference(current_model, test_dataset, test_shortcut)
                return {
                    "challenge_true_acc": preference["challenge_true_acc"],
                    "challenge_shortcut_acc": preference["challenge_shortcut_acc"],
                }

            _, curriculum_history = train_model(
                shortcut_dataset,
                test_dataset=test_dataset,
                config=trainer_config,
                extra_evaluator=curriculum_evaluator,
                training_schedule=[
                    (0, shortcut_dataset),
                    (curriculum_switch_step, true_dataset),
                ],
            )
            curriculum_rows.append(
                {
                    "subset_seed": subset_seed,
                    "init_seed": init_seed,
                    "report": circuit_curriculum_report(
                        curriculum_history.to_dict(),
                        switch_step=curriculum_switch_step,
                    ),
                    "history": curriculum_history.to_dict(),
                }
            )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    x = np.arange(len(summaries))
    ax.bar(x - 0.15, [summary["challenge_true_acc_mean"] for summary in summaries], width=0.3, label="True challenge")
    ax.bar(x + 0.15, [summary["challenge_shortcut_acc_mean"] for summary in summaries], width=0.3, label="Shortcut challenge")
    ax.set_xticks(x)
    ax.set_xticklabels([summary["composition"] for summary in summaries], rotation=20)
    ax.set_ylabel("Accuracy")
    ax.set_title("Circuit competition under composition shifts")
    ax.legend()
    ax = axes[1]
    preference_curves = []
    for row in curriculum_rows:
        history = row["history"]
        preference = np.asarray(history["extra_metrics"]["challenge_true_acc"]) - np.asarray(
            history["extra_metrics"]["challenge_shortcut_acc"]
        )
        preference_curves.append(preference)
        ax.plot(history["eval_steps"], preference, color="gray", alpha=0.25)
    if preference_curves:
        ax.plot(curriculum_rows[0]["history"]["eval_steps"], np.mean(preference_curves, axis=0), color="black", linewidth=2)
    ax.axvline(curriculum_switch_step, color="tab:red", linestyle="--", label="composition switch")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("True minus shortcut challenge accuracy")
    ax.set_title("Lagged circuit switch under staged composition")
    ax.legend()
    finalize_figure(fig, output_dir / "fig11_competition.png")
    save_payload(
        output_dir,
        "fig11_competition",
        {
            "common_challenge": {
                "size": int(len(test_dataset)),
                "indices": test_dataset.indices.tolist(),
                "seed": int(config["analysis"].get("competition_challenge_seed", 0)),
            },
            "summaries": summaries,
            "curriculum": {
                "switch_step": curriculum_switch_step,
                "rows": curriculum_rows,
                "mean_lag": float(
                    np.mean([row["report"]["lag"] for row in curriculum_rows if row["report"]["lag"] is not None])
                )
                if any(row["report"]["lag"] is not None for row in curriculum_rows)
                else None,
                "flip_rate": float(np.mean([row["report"]["flip_step"] is not None for row in curriculum_rows])),
            },
        },
    )


if __name__ == "__main__":
    main()
