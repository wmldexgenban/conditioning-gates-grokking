from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import GroupDataset, TrainingHistory, device_from_string, seed_everything
from src.onset import detect_onset


@dataclass
class TransformerConfig:
    d_model: int = 128
    n_head: int = 4
    n_layer: int = 2
    d_mlp: int = 256
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 0
    steps: int = 5000
    eval_every: int = 100
    seed: int = 0
    device: str = "auto"


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, channels)
        return self.proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_mlp: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_mlp),
            nn.GELU(),
            nn.Linear(d_mlp, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GrokkingTransformer(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, config: TransformerConfig) -> None:
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, config.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, 3, config.d_model))
        self.blocks = nn.ModuleList(
            [TransformerBlock(config.d_model, config.n_head, config.d_mlp, config.dropout) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, num_classes)

    def forward(self, tokens: torch.Tensor, return_hidden: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self.token_embed(tokens) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        hidden = x[:, -1, :]
        logits = self.head(hidden)
        if return_hidden:
            return logits, hidden
        return logits


def encode_dataset(dataset: GroupDataset) -> tuple[torch.Tensor, torch.Tensor]:
    sep_token = dataset.group.order
    tokens = np.stack([dataset.lhs, dataset.rhs, np.full(len(dataset), sep_token, dtype=np.int64)], axis=1)
    labels = dataset.target.astype(np.int64)
    return torch.tensor(tokens, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def train_model(
    train_dataset: GroupDataset,
    test_dataset: GroupDataset | None = None,
    config: TransformerConfig | None = None,
    early_stop_onset_threshold: float | None = None,
    early_stop_onset_window: int = 3,
    extra_evaluator: Callable[[GrokkingTransformer], dict[str, float]] | None = None,
    training_schedule: list[tuple[int, GroupDataset]] | None = None,
) -> tuple[GrokkingTransformer, TrainingHistory]:
    config = config or TransformerConfig()
    seed_everything(config.seed)
    device = device_from_string(config.device)
    schedule = training_schedule or [(0, train_dataset)]
    if schedule[0][0] != 0 or any(left[0] >= right[0] for left, right in zip(schedule, schedule[1:])):
        raise ValueError("Training schedule must start at step 0 and have strictly increasing phase starts")
    if any(dataset.group.order != train_dataset.group.order for _, dataset in schedule):
        raise ValueError("Every scheduled dataset must use the same group order")
    tokens, labels = encode_dataset(train_dataset)
    if test_dataset is None:
        test_dataset = train_dataset
    test_tokens, test_labels = encode_dataset(test_dataset)
    scheduled_labels = [encode_dataset(dataset)[1] for _, dataset in schedule]
    num_classes = int(max([test_labels.max().item(), *[item.max().item() for item in scheduled_labels]]) + 1)

    batch_size = config.batch_size if config.batch_size > 0 else len(train_dataset)
    full_batch = all(batch_size >= len(dataset) for _, dataset in schedule)
    if training_schedule is not None and not full_batch:
        raise ValueError("Scheduled training currently requires full-batch optimization")
    scheduled_batches = [
        (start, dataset, *[tensor.to(device) for tensor in encode_dataset(dataset)])
        for start, dataset in schedule
    ]
    train_loader = None if full_batch else DataLoader(TensorDataset(tokens, labels), batch_size=batch_size, shuffle=True, drop_last=False)

    model = GrokkingTransformer(vocab_size=train_dataset.group.order + 1, num_classes=num_classes, config=config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()

    history = TrainingHistory(
        config=asdict(config),
        train_size=len(train_dataset),
        eval_steps=[],
        train_loss=[],
        train_acc=[],
        test_loss=[],
        test_acc=[],
        weight_norm=[],
        frequency_energy=[],
        extra_metrics={"hidden_norm": []},
    )
    if training_schedule is not None:
        history.extra_metrics["schedule_phase"] = []

    step = 0
    while step < config.steps:
        if full_batch:
            phase_index = max(index for index, (start, _, _, _) in enumerate(scheduled_batches) if start <= step)
            _, active_train_dataset, batch_tokens, batch_labels = scheduled_batches[phase_index]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_tokens)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            step += 1
            if step % config.eval_every == 0 or step == 1 or step >= config.steps:
                metrics = evaluate_model(model, active_train_dataset, test_dataset, device=device)
                history.eval_steps.append(step)
                history.train_loss.append(metrics["train_loss"])
                history.train_acc.append(metrics["train_acc"])
                history.test_loss.append(metrics["test_loss"])
                history.test_acc.append(metrics["test_acc"])
                history.weight_norm.append(metrics["weight_norm"])
                history.frequency_energy.append(metrics["frequency_energy"])
                history.extra_metrics["hidden_norm"].append(metrics["hidden_norm"])
                if training_schedule is not None:
                    history.extra_metrics["schedule_phase"].append(float(phase_index))
                if extra_evaluator is not None:
                    for name, value in extra_evaluator(model).items():
                        history.extra_metrics.setdefault(name, []).append(float(value))
                if early_stop_onset_threshold is not None:
                    onset = detect_onset(
                        history.eval_steps,
                        history.test_acc,
                        threshold=early_stop_onset_threshold,
                        window=early_stop_onset_window,
                    )
                    if not onset.censored:
                        break
            continue
        for batch_tokens, batch_labels in train_loader:
            model.train()
            batch_tokens = batch_tokens.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_tokens)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            step += 1
            if step % config.eval_every == 0 or step == 1 or step >= config.steps:
                metrics = evaluate_model(model, train_dataset, test_dataset, device=device)
                history.eval_steps.append(step)
                history.train_loss.append(metrics["train_loss"])
                history.train_acc.append(metrics["train_acc"])
                history.test_loss.append(metrics["test_loss"])
                history.test_acc.append(metrics["test_acc"])
                history.weight_norm.append(metrics["weight_norm"])
                history.frequency_energy.append(metrics["frequency_energy"])
                history.extra_metrics["hidden_norm"].append(metrics["hidden_norm"])
                if extra_evaluator is not None:
                    for name, value in extra_evaluator(model).items():
                        history.extra_metrics.setdefault(name, []).append(float(value))
                if early_stop_onset_threshold is not None:
                    onset = detect_onset(
                        history.eval_steps,
                        history.test_acc,
                        threshold=early_stop_onset_threshold,
                        window=early_stop_onset_window,
                    )
                    if not onset.censored:
                        break
            if step >= config.steps:
                break
        if early_stop_onset_threshold is not None:
            onset = detect_onset(
                history.eval_steps,
                history.test_acc,
                threshold=early_stop_onset_threshold,
                window=early_stop_onset_window,
            )
            if not onset.censored:
                break
    return model, history


@torch.no_grad()
def evaluate_model(
    model: GrokkingTransformer,
    train_dataset: GroupDataset,
    test_dataset: GroupDataset,
    device: torch.device | None = None,
) -> dict[str, Any]:
    device = device or next(model.parameters()).device
    train_tokens, train_labels = encode_dataset(train_dataset)
    test_tokens, test_labels = encode_dataset(test_dataset)
    train_tokens = train_tokens.to(device)
    train_labels = train_labels.to(device)
    test_tokens = test_tokens.to(device)
    test_labels = test_labels.to(device)

    criterion = nn.CrossEntropyLoss()
    model.eval()
    train_logits, train_hidden = model(train_tokens, return_hidden=True)
    test_logits, test_hidden = model(test_tokens, return_hidden=True)
    train_loss = criterion(train_logits, train_labels).item()
    test_loss = criterion(test_logits, test_labels).item()
    train_acc = (train_logits.argmax(dim=-1) == train_labels).float().mean().item()
    test_acc = (test_logits.argmax(dim=-1) == test_labels).float().mean().item()
    weight_norm = math.sqrt(sum(param.detach().pow(2).sum().item() for param in model.parameters()))
    hidden_norm = test_hidden.norm(dim=-1).mean().item()
    target_order = int(test_dataset.metadata.get("target_order", max(int(test_labels.max().item()) + 1, test_dataset.group.order)))
    frequency_energy = compute_frequency_energy(test_logits.argmax(dim=-1).cpu().numpy(), test_dataset.target, target_order)
    return {
        "train_loss": float(train_loss),
        "train_acc": float(train_acc),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "weight_norm": float(weight_norm),
        "hidden_norm": float(hidden_norm),
        "frequency_energy": frequency_energy,
    }


def compute_frequency_energy(predictions: np.ndarray, targets: np.ndarray, order: int) -> list[float]:
    correct = (predictions == targets).astype(np.float64)
    by_output = np.zeros(order, dtype=np.float64)
    counts = np.zeros(order, dtype=np.float64)
    for is_correct, output in zip(correct, targets, strict=True):
        by_output[output] += is_correct
        counts[output] += 1.0
    by_output = np.divide(by_output, np.maximum(counts, 1.0))
    spectrum = np.fft.rfft(by_output)
    return np.abs(spectrum).tolist()


@torch.no_grad()
def extract_hidden_features(model: GrokkingTransformer, dataset: GroupDataset, device: torch.device | None = None) -> np.ndarray:
    device = device or next(model.parameters()).device
    tokens, _ = encode_dataset(dataset)
    tokens = tokens.to(device)
    model.eval()
    _, hidden = model(tokens, return_hidden=True)
    return hidden.cpu().numpy()


@torch.no_grad()
def predict_dataset(model: GrokkingTransformer, dataset: GroupDataset, device: torch.device | None = None) -> np.ndarray:
    device = device or next(model.parameters()).device
    tokens, _ = encode_dataset(dataset)
    tokens = tokens.to(device)
    model.eval()
    logits = model(tokens)
    return logits.argmax(dim=-1).cpu().numpy()
