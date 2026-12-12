from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class GroupSpec:
    name: str
    order: int
    elements: list[str]
    cayley_table: np.ndarray
    is_abelian: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GroupDataset:
    group: GroupSpec
    lhs: np.ndarray
    rhs: np.ndarray
    target: np.ndarray
    indices: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.lhs = np.asarray(self.lhs, dtype=np.int64)
        self.rhs = np.asarray(self.rhs, dtype=np.int64)
        self.target = np.asarray(self.target, dtype=np.int64)
        if self.indices is None:
            self.indices = np.arange(len(self.lhs), dtype=np.int64)
        else:
            self.indices = np.asarray(self.indices, dtype=np.int64)
        if not (len(self.lhs) == len(self.rhs) == len(self.target) == len(self.indices)):
            raise ValueError("lhs, rhs, target, and indices must have identical lengths")

    def __len__(self) -> int:
        return len(self.lhs)

    def subset(self, subset_indices: np.ndarray | list[int]) -> "GroupDataset":
        subset_indices = np.asarray(subset_indices, dtype=np.int64)
        return GroupDataset(
            group=self.group,
            lhs=self.lhs[subset_indices],
            rhs=self.rhs[subset_indices],
            target=self.target[subset_indices],
            indices=self.indices[subset_indices],
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group.name,
            "lhs": self.lhs.tolist(),
            "rhs": self.rhs.tolist(),
            "target": self.target.tolist(),
            "indices": self.indices.tolist(),
            "metadata": sanitize_for_json(self.metadata),
        }


@dataclass
class TrainingHistory:
    config: dict[str, Any]
    train_size: int
    eval_steps: list[int]
    train_loss: list[float]
    train_acc: list[float]
    test_loss: list[float]
    test_acc: list[float]
    weight_norm: list[float]
    frequency_energy: list[list[float]]
    extra_metrics: dict[str, list[float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_for_json(asdict(self))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_from_string(device: str | None = None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_for_json(value: Any) -> Any:
    if is_dataclass(value):
        return sanitize_for_json(asdict(value))
    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return None
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    return value


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(sanitize_for_json(payload), indent=2), encoding="utf-8")


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
