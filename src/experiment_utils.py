from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.common import ensure_dir, write_json
from src.score import load_calibration_bundle
from src.group_tasks import (
    build_full_dataset,
    composite_mod_group,
    cyclic_group,
    dihedral_group,
    direct_product_group,
    modular_addition_group,
    multiplicative_group_mod_prime,
    symmetric_group_3,
)
from src.train_grok import TransformerConfig


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_heldout_calibration_protocol(config)
    return config


def validate_heldout_calibration_protocol(config: dict[str, Any]) -> None:
    analysis = config.get("analysis", {})
    if not analysis.get("require_heldout_calibration", False):
        return
    task = config.get("task", {})
    if task.get("family") != "cyclic":
        raise ValueError("Held-out calibration validation currently requires a cyclic evaluation task")
    evaluation_modulus = int(task["modulus"])
    development_moduli = {int(value) for value in analysis.get("calibration_dev_moduli", [])}
    if not development_moduli:
        raise ValueError("Held-out calibration validation requires calibration_dev_moduli")
    if evaluation_modulus in development_moduli:
        raise ValueError(
            f"Evaluation modulus Z_{evaluation_modulus} overlaps the development calibration moduli"
        )


def build_group_from_config(config: dict[str, Any]):
    family = config["task"]["family"]
    if family == "cyclic":
        return cyclic_group(config["task"]["modulus"])
    if family == "composite":
        return composite_mod_group(config["task"]["modulus"])
    if family == "multiplicative_prime":
        return multiplicative_group_mod_prime(config["task"]["prime"])
    if family == "direct_product":
        return direct_product_group(config["task"]["factors"])
    if family == "s3":
        return symmetric_group_3()
    if family == "dihedral":
        return dihedral_group(config["task"]["n"])
    raise ValueError(f"Unsupported task family: {family}")


def build_dataset_from_config(config: dict[str, Any]):
    group = build_group_from_config(config)
    return build_full_dataset(group)


def build_training_config(config: dict[str, Any], **overrides: Any) -> TransformerConfig:
    payload = dict(config["training"])
    payload.update(overrides)
    return TransformerConfig(**payload)


def resolve_seed_axes(
    config: dict[str, Any],
    *,
    subset_key: str = "subset_seeds",
    init_key: str = "init_seeds",
    fallback_key: str = "replicate_seeds",
) -> tuple[list[int], list[int]]:
    analysis = config.get("analysis", {})
    fallback = list(analysis.get(fallback_key, []))
    subset_seeds = list(analysis.get(subset_key, fallback))
    init_seeds = list(analysis.get(init_key, fallback))
    return subset_seeds, init_seeds


def resolve_group_regime(
    config: dict[str, Any],
    group_name: str,
    *,
    default_train_fraction: float,
    default_lambda: float,
    default_steps: int,
) -> dict[str, float | int]:
    override = config.get("analysis", {}).get("group_regimes", {}).get(group_name, {})
    return {
        "train_fraction": float(override.get("train_fraction", default_train_fraction)),
        "lambda": float(override.get("lambda", default_lambda)),
        "steps": int(override.get("steps", default_steps)),
    }


def result_dir(config: dict[str, Any], script_name: str) -> Path:
    root = ensure_dir(config.get("output_root", "results"))
    return ensure_dir(root / script_name)


def save_payload(base_dir: Path, stem: str, payload: dict[str, Any]) -> None:
    write_json(base_dir / f"{stem}.json", payload)


def experiment_run_signature(
    config: dict[str, Any],
    experiment: str,
    calibration_bundle: dict[str, Any] | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    signature_payload = {
        "schema_version": 1,
        "experiment": experiment,
        "config": config,
        "calibration_bundle": calibration_bundle,
        "extra": extra or {},
    }
    encoded = json.dumps(signature_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return {
        "schema_version": 1,
        "experiment": experiment,
        "fingerprint": hashlib.sha256(encoded).hexdigest(),
        "calibration_bundle_version": int(calibration_bundle.get("version", 0)) if calibration_bundle else None,
    }


def require_matching_run_signature(
    payload: dict[str, Any],
    expected: dict[str, Any],
    source_path: str | Path,
) -> None:
    if payload.get("run_signature") != expected:
        raise ValueError(
            f"Cached result {source_path} does not match the current config/calibration definition; "
            "rerun its producing experiment first"
        )


def mean_std_curves(histories: list[dict[str, Any]], field: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray([history[field] for history in histories], dtype=np.float64)
    return values.mean(axis=0), values.std(axis=0)


def finalize_figure(fig: plt.Figure, path: Path) -> None:
    ensure_dir(path.parent)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def maybe_load_calibration(config: dict[str, Any], allow_missing: bool = False) -> dict[str, Any] | None:
    path = config.get("analysis", {}).get("calibration_bundle")
    if not path:
        return None
    candidate = Path(path)
    if not candidate.exists():
        if allow_missing:
            return None
        raise FileNotFoundError(f"Calibration bundle not found: {candidate}")
    bundle = load_calibration_bundle(candidate)
    score_capacity_scale = config.get("analysis", {}).get("score_capacity_scale")
    if score_capacity_scale is not None:
        bundle["score_capacity_scale"] = float(score_capacity_scale)
    return bundle
