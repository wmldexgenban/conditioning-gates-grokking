from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment_utils import (
    build_dataset_from_config,
    build_training_config,
    experiment_run_signature,
    finalize_figure,
    load_config,
    maybe_load_calibration,
    result_dir,
    save_payload,
)
from src.logo import LOGO_RESULT_SCHEMA_VERSION, run_logo_experiment
from src.matched_pairs import build_fullrank_candidates, select_logo_candidate_by_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tier1.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = result_dir(config, "fig03_logo")
    full_dataset = build_dataset_from_config(config)
    calibration_bundle = maybe_load_calibration(config)
    train_size = int(len(full_dataset) * config["task"]["train_fraction"])
    lam = config["analysis"]["lambda"]
    candidates = build_fullrank_candidates(
        full_dataset,
        train_size,
        lam,
        full_dataset.group.order,
        seeds=config["analysis"]["candidate_seeds"],
        skews=[float(v) for v in config["analysis"].get("candidate_skews", [0.0, 0.25, 0.5, 0.75, 1.0])],
        axes=[str(v) for v in config["analysis"].get("candidate_axes", ["output", "token"])],
        calibration_bundle=calibration_bundle,
    )
    candidate = select_logo_candidate_by_score(
        candidates,
        strategy=config["analysis"].get("logo_candidate_strategy"),
        subset_seed=config["analysis"].get("logo_candidate_seed"),
    )
    logo_init_seeds = list(
        config["analysis"].get(
            "logo_init_seeds",
            [config["analysis"].get("logo_init_seed", config["analysis"]["init_seeds"][0])],
        )
    )
    logo_steps = int(config["analysis"].get("logo_steps", config["training"]["steps"]))
    trainer_config = build_training_config(config, seed=logo_init_seeds[0], weight_decay=lam, steps=logo_steps)
    mask = np.ones(len(full_dataset), dtype=bool)
    mask[candidate.dataset.indices] = False
    test_dataset = full_dataset.subset(np.flatnonzero(mask))
    group_scheme = config["analysis"]["group_scheme"]
    ablation_doses = None
    ablation_budget = None
    if group_scheme == "conditioning_ablation":
        ablation_doses = [float(v) for v in config["analysis"].get("ablation_doses", list(np.linspace(0.0, 0.9, 10)))]
        ablation_budget = config["analysis"].get("ablation_budget")
        if ablation_budget is not None:
            ablation_budget = int(ablation_budget)
    payload = run_logo_experiment(
        candidate.dataset,
        test_dataset=test_dataset,
        lam=lam,
        p=full_dataset.group.order,
        trainer_config=trainer_config,
        group_scheme=group_scheme,
        onset_threshold=config["analysis"]["onset_threshold"],
        onset_window=config["analysis"]["onset_window"],
        calibration_bundle=calibration_bundle,
        init_seeds=logo_init_seeds,
        ablation_doses=ablation_doses,
        ablation_budget=ablation_budget,
        ablation_seed=int(config["analysis"].get("ablation_seed", 0)),
        ablation_preserve_certificate=bool(config["analysis"].get("ablation_preserve_certificate", True)),
    )
    payload["candidate"] = candidate.to_dict()
    payload["selection_policy"] = {
        "type": "frozen_score_only",
        "init_seeds": logo_init_seeds,
        "candidate_strategy": config["analysis"].get("logo_candidate_strategy"),
        "candidate_seed": config["analysis"].get("logo_candidate_seed"),
    }
    payload["run_signature"] = experiment_run_signature(
        config,
        "fig03_logo",
        calibration_bundle,
        extra={"logo_result_schema_version": LOGO_RESULT_SCHEMA_VERSION},
    )
    records = payload["records"]
    x = np.arange(len(records))
    fig, ax1 = plt.subplots(figsize=(8, 4))
    bars = ax1.bar(x - 0.2, [record["delta_duration"] for record in records], width=0.4, label="Delta duration")
    for bar, record in zip(bars, records, strict=True):
        if record["event_rate"] < 1.0:
            bar.set_hatch("//")
    ax1.set_ylabel("Onset shift / censoring lower bound")
    ax2 = ax1.twinx()
    ax2.plot(x + 0.2, [record["delta_g"] for record in records], color="tab:red", marker="o", label="Delta g")
    ax2.set_ylabel("Score drop")
    ax1.set_xticks(x)
    ax1.set_xticklabels([record["group_name"] for record in records], rotation=45, ha="right")
    if group_scheme == "conditioning_ablation":
        ax1.set_xlabel("Conditioning-ablation dose (identifiability held fixed)")
        ax1.set_title("LOGO criticality by conditioning-ablation dose")
    else:
        ax1.set_title("LOGO criticality by group")
    finalize_figure(fig, output_dir / "fig03_logo.png")
    save_payload(output_dir, "fig03_logo", payload)


if __name__ == "__main__":
    main()
