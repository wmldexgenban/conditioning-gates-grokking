from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decomp import margin_decomposition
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
    output_dir = result_dir(config, "fig05_decomp")
    calibration_bundle = maybe_load_calibration(config)
    cached_logo_path = Path(config.get("output_root", "results")) / "fig03_logo" / "fig03_logo.json"
    if not cached_logo_path.exists():
        raise FileNotFoundError(f"Run fig03_logo.py before fig05_decomp.py: {cached_logo_path}")
    logo_payload = read_json(cached_logo_path)
    expected_signature = experiment_run_signature(
        config,
        "fig03_logo",
        calibration_bundle,
        extra={"logo_result_schema_version": LOGO_RESULT_SCHEMA_VERSION},
    )
    require_matching_run_signature(logo_payload, expected_signature, cached_logo_path)
    summary = margin_decomposition(logo_payload)
    fig, ax = plt.subplots(figsize=(6, 4))
    keys = [
        "conditioning_margin_contribution",
        "coverage_margin_contribution",
        "pair_margin_contribution",
        "capacity_margin_contribution",
        "power_baseline_offset",
    ]
    ax.bar(keys, [summary[key] for key in keys])
    ax.set_title("Margin decomposition")
    ax.set_ylabel("Contribution")
    ax.tick_params(axis="x", rotation=20)
    finalize_figure(fig, output_dir / "fig05_decomp.png")
    save_payload(output_dir, "fig05_decomp", {"logo": logo_payload, "summary": summary})


if __name__ == "__main__":
    main()
