from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibrate import (
    CALIBRATION_BUNDLE_VERSION,
    CALIBRATION_RECORD_SCHEMA_VERSION,
    CAPACITY_PROXY_VERSION,
    CompositionSpec,
    fit_calibration_bundle,
    load_partial_calibration_records,
    run_capacity_calibration,
    save_calibration_bundle,
    transport_check,
)
from src.common import write_json
from src.experiment_utils import build_training_config, finalize_figure, load_config, resolve_seed_axes, result_dir, save_payload
from src.group_tasks import modular_addition_group


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full_gpu.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = result_dir(config, "fig00_calibration")
    dev_groups = [modular_addition_group(modulus) for modulus in config["analysis"]["calibration_dev_moduli"]]
    trainer_config = build_training_config(config, steps=config["analysis"].get("calibration_steps", config["training"]["steps"]))
    subset_seeds, init_seeds = resolve_seed_axes(
        config,
        subset_key="calibration_subset_seeds",
        init_key="calibration_init_seeds",
        fallback_key="calibration_seeds",
    )
    partial_path = output_dir / "calibration_records.partial.json"
    calibration_lambdas = config["analysis"].get("calibration_lambdas", config["analysis"]["lambdas"])
    raw_design_points = config["analysis"].get("calibration_compositions", config["analysis"]["compositions"])
    design_points = [CompositionSpec.from_config(entry) for entry in raw_design_points]
    excitation_mode = str(config["analysis"].get("excitation_mode", "product"))
    memorization_threshold = float(config["analysis"].get("calibration_memorization_threshold", 0.99))
    memorization_window = int(config["analysis"].get("calibration_memorization_window", 2))
    run_signature = {
        "bundle_version": CALIBRATION_BUNDLE_VERSION,
        "record_schema_version": CALIBRATION_RECORD_SCHEMA_VERSION,
        "capacity_proxy_version": CAPACITY_PROXY_VERSION,
        "dev_moduli": [group.order for group in dev_groups],
        "lambdas": calibration_lambdas,
        "compositions": [spec.to_dict() for spec in design_points],
        "excitation_mode": excitation_mode,
        "train_fraction": config["task"]["train_fraction"],
        "subset_seeds": subset_seeds,
        "init_seeds": init_seeds,
        "trainer_config": trainer_config.__dict__,
        "onset_threshold": config["analysis"]["onset_threshold"],
        "onset_window": config["analysis"]["onset_window"],
        "memorization_threshold": memorization_threshold,
        "memorization_window": memorization_window,
    }
    existing_records = load_partial_calibration_records(partial_path, expected_signature=run_signature)
    total_runs = (
        len(dev_groups)
        * len(calibration_lambdas)
        * len(design_points)
        * len(subset_seeds)
        * len(init_seeds)
    )

    def save_progress(current_records):
        write_json(
            partial_path,
            {
                "state": "running",
                "completed_runs": len(current_records),
                "total_runs": total_runs,
                "run_signature": run_signature,
                "records": [record.to_dict() for record in current_records],
            },
        )
        print(f"calibration progress {len(current_records)}/{total_runs}", flush=True)

    records = run_capacity_calibration(
        dev_groups=dev_groups,
        lambdas=calibration_lambdas,
        design_points=design_points,
        train_fraction=config["task"]["train_fraction"],
        trainer_config=trainer_config,
        subset_seeds=subset_seeds,
        init_seeds=init_seeds,
        onset_threshold=config["analysis"]["onset_threshold"],
        onset_window=config["analysis"]["onset_window"],
        memorization_threshold=memorization_threshold,
        memorization_window=memorization_window,
        existing_records=existing_records,
        progress_callback=save_progress,
    )
    bundle = fit_calibration_bundle(records, excitation_mode=excitation_mode)
    if len(dev_groups) >= 2:
        fit_moduli = [group.order for group in dev_groups[:-1]]
        validate_moduli = [dev_groups[-1].order]
        bundle["transport"] = transport_check(records, fit_moduli=fit_moduli, validate_moduli=validate_moduli)
    bundle_path = output_dir / "calibration_bundle.json"
    save_calibration_bundle(bundle, bundle_path)
    write_json(
        partial_path,
        {
            "state": "complete",
            "completed_runs": len(records),
            "total_runs": total_runs,
            "run_signature": run_signature,
            "records": [record.to_dict() for record in records],
        },
    )
    grid = bundle["diagnostics"]["lambda_composition_grid"]
    labels = sorted(grid.keys())
    corrs = [grid[label]["correlation"] for label in labels]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(labels)), corrs)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Proxy vs measured correlation")
    ax.set_title("Calibration diagnostics across lambda x composition")
    finalize_figure(fig, output_dir / "fig00_calibration.png")
    save_payload(
        output_dir,
        "fig00_calibration",
        {
            "records": [record.to_dict() for record in records],
            "bundle": bundle,
            "bundle_path": str(bundle_path),
        },
    )


if __name__ == "__main__":
    main()
