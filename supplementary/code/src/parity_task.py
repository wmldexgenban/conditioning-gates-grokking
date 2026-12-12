from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import TrainingHistory, device_from_string, seed_everything


@dataclass
class ParityConfig:
    n_bits: int = 16
    support: tuple[int, ...] = (0, 3, 7)
    train_size: int = 512
    test_size: int = 512
    width: int = 128
    depth: int = 2
    lr: float = 1e-3
    weight_decay: float = 1e-2
    steps: int = 3000
    batch_size: int = 128
    eval_every: int = 100
    seed: int = 0
    device: str = "auto"


class ParityMLP(nn.Module):
    def __init__(self, n_bits: int, width: int, depth: int) -> None:
        super().__init__()
        layers = []
        in_features = n_bits
        for _ in range(depth):
            layers.append(nn.Linear(in_features, width))
            layers.append(nn.GELU())
            in_features = width
        layers.append(nn.Linear(in_features, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def generate_sparse_parity_data(config: ParityConfig, split: str = "train") -> tuple[torch.Tensor, torch.Tensor]:
    size = config.train_size if split == "train" else config.test_size
    rng = np.random.default_rng(config.seed + (0 if split == "train" else 10_000))
    inputs = rng.integers(0, 2, size=(size, config.n_bits), dtype=np.int64)
    parity = np.mod(np.sum(inputs[:, list(config.support)], axis=1), 2)
    return torch.tensor(inputs, dtype=torch.float32), torch.tensor(parity, dtype=torch.long)


def train_parity_model(config: ParityConfig) -> tuple[ParityMLP, TrainingHistory]:
    seed_everything(config.seed)
    device = device_from_string(config.device)
    train_x, train_y = generate_sparse_parity_data(config, split="train")
    test_x, test_y = generate_sparse_parity_data(config, split="test")
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=config.batch_size, shuffle=True)
    model = ParityMLP(config.n_bits, config.width, config.depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = TrainingHistory(
        config=asdict(config),
        train_size=len(train_x),
        eval_steps=[],
        train_loss=[],
        train_acc=[],
        test_loss=[],
        test_acc=[],
        weight_norm=[],
        frequency_energy=[],
        extra_metrics={},
    )
    step = 0
    while step < config.steps:
        for batch_x, batch_y in loader:
            model.train()
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            step += 1
            if step % config.eval_every == 0 or step == 1 or step >= config.steps:
                metrics = evaluate_parity_model(model, train_x, train_y, test_x, test_y, device=device)
                history.eval_steps.append(step)
                history.train_loss.append(metrics["train_loss"])
                history.train_acc.append(metrics["train_acc"])
                history.test_loss.append(metrics["test_loss"])
                history.test_acc.append(metrics["test_acc"])
                history.weight_norm.append(metrics["weight_norm"])
                history.frequency_energy.append([])
            if step >= config.steps:
                break
    return model, history


def train_parity_on_inputs(
    train_inputs: np.ndarray,
    train_labels: np.ndarray,
    test_inputs: np.ndarray,
    test_labels: np.ndarray,
    config: ParityConfig,
    early_stop_onset_threshold: float | None = None,
    early_stop_onset_window: int = 3,
) -> tuple[ParityMLP, TrainingHistory]:
    """Train on externally supplied (composition-sampled) inputs/labels.

    Mirrors :func:`train_parity_model` exactly but takes the training set from
    outside, so a caller can vary the support-pattern composition (skew) while
    holding the model, optimizer, budget, and held-out test set fixed. The
    test set is a fresh uniform sample of parity examples (the generalization
    target), independent of the skewed training composition.
    """
    seed_everything(config.seed)
    device = device_from_string(config.device)
    # Keep the whole task resident on-device: at parity scale (few hundred rows,
    # tiny MLP) the DataLoader host<->device round trip and per-batch kernel
    # launches dominate. Full-batch GD on GPU-resident tensors removes both and
    # is stable for sparse parity.
    train_x = torch.tensor(train_inputs, dtype=torch.float32, device=device)
    train_y = torch.tensor(train_labels, dtype=torch.long, device=device)
    test_x = torch.tensor(test_inputs, dtype=torch.float32, device=device)
    test_y = torch.tensor(test_labels, dtype=torch.long, device=device)
    model = ParityMLP(config.n_bits, config.width, config.depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = TrainingHistory(
        config=asdict(config),
        train_size=len(train_x),
        eval_steps=[],
        train_loss=[],
        train_acc=[],
        test_loss=[],
        test_acc=[],
        weight_norm=[],
        frequency_energy=[],
        extra_metrics={},
    )
    for step in range(1, config.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        if step % config.eval_every == 0 or step == 1 or step == config.steps:
            model.eval()
            with torch.no_grad():
                train_logits = model(train_x)
                test_logits = model(test_x)
                train_loss = criterion(train_logits, train_y).item()
                test_loss = criterion(test_logits, test_y).item()
                train_acc = (train_logits.argmax(-1) == train_y).float().mean().item()
                test_acc = (test_logits.argmax(-1) == test_y).float().mean().item()
                weight_norm = float(sum(p.detach().pow(2).sum().item() for p in model.parameters()) ** 0.5)
            history.eval_steps.append(step)
            history.train_loss.append(float(train_loss))
            history.train_acc.append(float(train_acc))
            history.test_loss.append(float(test_loss))
            history.test_acc.append(float(test_acc))
            history.weight_norm.append(weight_norm)
            history.frequency_energy.append([])
            if early_stop_onset_threshold is not None and len(history.test_acc) >= early_stop_onset_window:
                recent = history.test_acc[-early_stop_onset_window:]
                if all(a >= early_stop_onset_threshold for a in recent):
                    break
    return model, history


@torch.no_grad()
def evaluate_parity_model(
    model: ParityMLP,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    criterion = nn.CrossEntropyLoss()
    model.eval()
    train_logits = model(train_x.to(device))
    test_logits = model(test_x.to(device))
    train_loss = criterion(train_logits, train_y.to(device)).item()
    test_loss = criterion(test_logits, test_y.to(device)).item()
    train_acc = (train_logits.argmax(dim=-1) == train_y.to(device)).float().mean().item()
    test_acc = (test_logits.argmax(dim=-1) == test_y.to(device)).float().mean().item()
    weight_norm = float(sum(param.detach().pow(2).sum().item() for param in model.parameters()) ** 0.5)
    return {
        "train_loss": float(train_loss),
        "train_acc": float(train_acc),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "weight_norm": weight_norm,
    }
