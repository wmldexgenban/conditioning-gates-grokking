from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment_utils import build_dataset_from_config, finalize_figure, load_config, maybe_load_calibration, result_dir, save_payload
from src.matched_pairs import build_fullrank_candidates
from src.richness_ortho import effective_richness, select_richness_orthogonal_pair_with_limits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tier1.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = result_dir(config, "fig06_richness_ortho")
    full_dataset = build_dataset_from_config(config)
    calibration_bundle = maybe_load_calibration(config)
    train_size = int(len(full_dataset) * config["task"]["train_fraction"])
    lam = config["analysis"]["lambda"]
    richness_seed_count = int(config["analysis"].get("richness_candidate_seed_count", 64))
    richness_seeds = list(range(richness_seed_count))
    candidates = build_fullrank_candidates(
        full_dataset,
        train_size=train_size,
        lam=lam,
        p=full_dataset.group.order,
        seeds=richness_seeds,
        skews=[float(v) for v in config["analysis"].get("candidate_skews", [0.0, 0.25, 0.5, 0.75, 1.0])],
        axes=[str(v) for v in config["analysis"].get("candidate_axes", ["output", "token"])],
        calibration_bundle=calibration_bundle,
    )
    pair = select_richness_orthogonal_pair_with_limits(
        candidates,
        max_normalized_nuisance=float(config["analysis"].get("richness_max_normalized_nuisance", 2.0)),
        max_nuisance_component_z=float(config["analysis"].get("richness_max_nuisance_component_z", 1.0)),
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    for candidate in candidates:
        ax.scatter(candidate.score["g"], effective_richness(candidate.dataset), color="gray", alpha=0.5)
    ax.scatter(pair.left.score["g"], pair.richness_left, color="tab:blue", label="Left")
    ax.scatter(pair.right.score["g"], pair.richness_right, color="tab:orange", label="Right")
    ax.set_xlabel("g score")
    ax.set_ylabel("Effective richness")
    ax.set_title("Richness-orthogonal matched pairs")
    ax.legend()
    finalize_figure(fig, output_dir / "fig06_richness_ortho.png")
    payload = pair.to_dict()
    payload["candidate_count"] = len(candidates)
    payload["candidate_seed_count"] = richness_seed_count
    save_payload(output_dir, "fig06_richness_ortho", payload)


if __name__ == "__main__":
    main()
