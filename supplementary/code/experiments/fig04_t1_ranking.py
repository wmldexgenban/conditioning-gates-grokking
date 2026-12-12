from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attribution_survival import fit_group_survival_datamodel
from src.common import read_json
from src.experiment_utils import (
    experiment_run_signature,
    finalize_figure,
    load_config,
    maybe_load_calibration,
    require_matching_run_signature,
    result_dir,
    save_payload,
)
from src.logo import LOGO_RESULT_SCHEMA_VERSION


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tier1.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = result_dir(config, "fig04_t1_ranking")
    calibration_bundle = maybe_load_calibration(config)
    cached_logo_path = Path(config.get("output_root", "results")) / "fig03_logo" / "fig03_logo.json"
    if not cached_logo_path.exists():
        raise FileNotFoundError(f"Run fig03_logo.py before fig04_t1_ranking.py: {cached_logo_path}")
    logo_payload = read_json(cached_logo_path)
    expected_signature = experiment_run_signature(
        config,
        "fig03_logo",
        calibration_bundle,
        extra={"logo_result_schema_version": LOGO_RESULT_SCHEMA_VERSION},
    )
    require_matching_run_signature(logo_payload, expected_signature, cached_logo_path)
    summary = fit_group_survival_datamodel(logo_payload)
    records = logo_payload["records"]
    fig, ax = plt.subplots(figsize=(6, 5))
    for record in records:
        marker = "o" if record.get("event_rate", record["event"]) == 1.0 else "v"
        ax.scatter(record["delta_g"], record["delta_duration"], marker=marker, color="tab:blue")
        ax.scatter(record["delta_power"], record["delta_duration"], marker=marker, color="tab:orange")
    ax.scatter([], [], label="g", color="tab:blue")
    ax.scatter([], [], label="power", color="tab:orange")
    ax.set_xlabel("Predictor")
    ax.set_ylabel("LOGO onset shift / censoring lower bound")
    ax.set_title("Tier 1 ranking against LOGO criticality")
    ax.legend()
    finalize_figure(fig, output_dir / "fig04_t1_ranking.png")
    save_payload(output_dir, "fig04_t1_ranking", {"logo": logo_payload, "summary": summary.to_dict()})


if __name__ == "__main__":
    main()
