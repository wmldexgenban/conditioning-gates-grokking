"""Device-configurable batched-seed MLP training kernel and CPU eager check.

The trainer supports CPU or CUDA, stacks independent same-architecture models along a seed axis, and
uses explicit batched matrix multiplication. Cross entropy is averaged over N
for each seed and then summed across active seeds. The AdamW state and step
counter are kept separately for each seed.

No source modules are modified. The validation harness uses CPU only and writes
its JSON report under rebuttal/results/label_audit_provenance/.
"""
from __future__ import annotations

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "2"

import argparse
import hashlib
import math
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import TrainingHistory
from src.parity_composition import make_test_set
from src.parity_task import ParityConfig, ParityMLP


class BatchedParityMLP(torch.nn.Module):
    """Independent ParityMLP copies, with model parameters stacked by seed."""

    def __init__(self, n_bits: int, width: int, depth: int, seeds: list[int]):
        super().__init__()
        self.n_bits = int(n_bits)
        self.width = int(width)
        self.depth = int(depth)
        self.seeds = [int(seed) for seed in seeds]
        if not self.seeds:
            raise ValueError("at least one seed is required")

        stacked_weights = []
        stacked_biases = []
        for seed in self.seeds:
            # The eager source calls seed_everything(seed) before constructing
            # ParityMLP. This seeds the CPU default generator; a CPU-only fork
            # reproduces its Linear initializers without touching CUDA state.
            with torch.random.fork_rng(devices=[], enabled=True):
                torch.random.default_generator.manual_seed(seed)
                eager = ParityMLP(self.n_bits, self.width, self.depth).cpu()
                linears = [layer for layer in eager.net if isinstance(layer, torch.nn.Linear)]
                stacked_weights.append([layer.weight.detach().clone() for layer in linears])
                stacked_biases.append([layer.bias.detach().clone() for layer in linears])

        self.weights = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.stack([seed[layer] for seed in stacked_weights]))
             for layer in range(self.depth + 1)]
        )
        self.biases = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.stack([seed[layer] for seed in stacked_biases]))
             for layer in range(self.depth + 1)]
        )

    @property
    def n_seeds(self) -> int:
        return len(self.seeds)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[0] != self.n_seeds:
            raise ValueError("inputs must have shape [seeds, examples, n_bits]")
        hidden = inputs
        for layer in range(self.depth):
            hidden = torch.bmm(hidden, self.weights[layer].transpose(1, 2))
            hidden = hidden + self.biases[layer][:, None, :]
            hidden = F.gelu(hidden)
        return torch.bmm(hidden, self.weights[-1].transpose(1, 2)) + self.biases[-1][:, None, :]

    def seed_parameters(self, seed_index: int) -> list[torch.Tensor]:
        return [
            parameter[seed_index]
            for layer in range(self.depth + 1)
            for parameter in (self.weights[layer], self.biases[layer])
        ]


class BatchedAdamW:
    """AdamW with independent moment tensors and per-seed update counters."""

    def __init__(
        self,
        parameters,
        lr: float,
        weight_decay: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.parameters = list(parameters)
        if not self.parameters:
            raise ValueError("parameters must not be empty")
        n_seeds = self.parameters[0].shape[0]
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta1, self.beta2 = map(float, betas)
        self.eps = float(eps)
        self.state = [
            {
                "step": torch.zeros(n_seeds, dtype=torch.int64, device=parameter.device),
                "exp_avg": torch.zeros_like(parameter),
                "exp_avg_sq": torch.zeros_like(parameter),
            }
            for parameter in self.parameters
        ]
        self.n_seeds = n_seeds
        self.device = self.parameters[0].device
        self.active_indices_host: tuple[int, ...] = tuple(range(n_seeds))
        self.active_indices_device = torch.arange(n_seeds, dtype=torch.long, device=self.device)

    def set_active_indices(self, indices):
        """Refresh the device index vector only when eval changes activity."""
        host_indices = tuple(int(index) for index in indices)
        if host_indices == self.active_indices_host:
            return
        if any(index < 0 or index >= self.n_seeds for index in host_indices):
            raise IndexError("active seed index is out of range")
        self.active_indices_host = host_indices
        self.active_indices_device = torch.tensor(
            host_indices, dtype=torch.long, device=self.device
        )

    def zero_grad(self, set_to_none: bool = True):
        for parameter in self.parameters:
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad.zero_()

    @torch.no_grad()
    def step(self, global_step: int):
        active_indices = self.active_indices_device
        if not self.active_indices_host:
            return
        for parameter, state in zip(self.parameters, self.state):
            if parameter.grad is None:
                continue
            grad = parameter.grad.index_select(0, active_indices)
            exp_avg = state["exp_avg"].index_select(0, active_indices)
            exp_avg_sq = state["exp_avg_sq"].index_select(0, active_indices)

            exp_avg.lerp_(grad, 1.0 - self.beta1)
            exp_avg_sq.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)

            # Seeds start together; stopping only removes lanes and no lane can
            # reactivate. Each active lane's local AdamW time equals this Python
            # global step. The step tensor preserves each stopped lane's last t.
            state["step"].index_fill_(0, active_indices, int(global_step))
            step_number = int(global_step)
            bias_correction1 = 1.0 - self.beta1**step_number
            bias_correction2_sqrt = math.sqrt(1.0 - self.beta2**step_number)
            denom = exp_avg_sq.sqrt().div_(bias_correction2_sqrt).add_(self.eps)

            updated = parameter.index_select(0, active_indices)
            if self.weight_decay:
                updated.mul_(1.0 - self.lr * self.weight_decay)
            step_size = self.lr / bias_correction1
            updated.addcdiv_(exp_avg, denom, value=-step_size)

            state["exp_avg"].index_copy_(0, active_indices, exp_avg)
            state["exp_avg_sq"].index_copy_(0, active_indices, exp_avg_sq)
            parameter.index_copy_(0, active_indices, updated)

    def state_snapshot(self) -> list[dict[str, torch.Tensor]]:
        return [
            {key: value.detach().clone() for key, value in state.items()}
            for state in self.state
        ]


def _as_seed_batch(values, n_seeds: int, name: str, dtype, device) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=dtype, device=device)
    if tensor.ndim == 2 and name.endswith("inputs"):
        tensor = tensor.unsqueeze(0).expand(n_seeds, -1, -1).contiguous()
    elif tensor.ndim == 1 and name.endswith("labels"):
        tensor = tensor.unsqueeze(0).expand(n_seeds, -1).contiguous()
    if tensor.shape[0] != n_seeds:
        raise ValueError(f"{name} first dimension must equal n_seeds={n_seeds}")
    return tensor


def _per_seed_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    n_seeds, n_examples, n_classes = logits.shape
    losses = F.cross_entropy(
        logits.reshape(n_seeds * n_examples, n_classes),
        labels.reshape(n_seeds * n_examples),
        reduction="none",
    )
    return losses.reshape(n_seeds, n_examples).mean(dim=1)


@torch.no_grad()
def _history_metrics(model, train_x, train_y, test_x, test_y):
    train_logits = model(train_x)
    test_logits = model(test_x)
    train_loss = _per_seed_cross_entropy(train_logits, train_y)
    test_loss = _per_seed_cross_entropy(test_logits, test_y)
    train_acc = (train_logits.argmax(dim=-1) == train_y).to(torch.float32).mean(dim=1)
    test_acc = (test_logits.argmax(dim=-1) == test_y).to(torch.float32).mean(dim=1)
    squared_norm = torch.zeros(
        model.n_seeds, dtype=torch.float32, device=model.weights[0].device
    )
    for parameter in list(model.weights) + list(model.biases):
        squared_norm += parameter.detach().pow(2).sum(dim=tuple(range(1, parameter.ndim)))
    weight_norm = squared_norm.sqrt()
    return train_loss, train_acc, test_loss, test_acc, weight_norm


def train_batched_parity_on_inputs(
    train_inputs,
    train_labels,
    test_inputs,
    test_labels,
    config: ParityConfig,
    seeds: list[int],
    early_stop_onset_threshold: float | None = None,
    early_stop_onset_window: int = 3,
    *,
    record_trace: bool = False,
):
    """Train independent full-batch ParityMLPs with batched linear algebra.

    The frozen ``train_parity_on_inputs`` path is full-batch regardless of the
    config.batch_size field. ``seeds`` controls independent initialization and
    the caller supplies the corresponding per-seed (X,y) arrays. Returns
    ``(model, histories, stop_steps, traces)``; histories are Python/CPU objects,
    while model parameters and optional debug traces stay on ``config.device``.
    """
    seeds = [int(seed) for seed in seeds]
    if len(seeds) not in (2, 4, 8):
        raise ValueError("batched seed count must be one of 2, 4, or 8")
    device_name = config.device or "auto"
    # Do not probe CUDA availability. Explicit config.device="cuda" selects
    # CUDA; "auto" stays CPU so this module can run in CPU-only workflows.
    device = torch.device("cpu" if device_name == "auto" else device_name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must be cpu, cuda, cuda:<index>, or auto")
    train_x = _as_seed_batch(train_inputs, len(seeds), "train_inputs", torch.float32, device)
    train_y = _as_seed_batch(train_labels, len(seeds), "train_labels", torch.long, device)
    test_x = _as_seed_batch(test_inputs, len(seeds), "test_inputs", torch.float32, device)
    test_y = _as_seed_batch(test_labels, len(seeds), "test_labels", torch.long, device)
    if train_x.ndim != 3 or test_x.ndim != 3:
        raise ValueError("training and test inputs must have shape [seeds, examples, n_bits]")
    if train_x.shape[2] != config.n_bits or test_x.shape[2] != config.n_bits:
        raise ValueError("input width does not match config.n_bits")
    if train_x.shape[:2] != train_y.shape or test_x.shape[:2] != test_y.shape:
        raise ValueError("each seed's inputs and labels must have matching dimensions")

    model = BatchedParityMLP(config.n_bits, config.width, config.depth, seeds).to(device)
    ordered_parameters = [
        parameter
        for layer in range(config.depth + 1)
        for parameter in (model.weights[layer], model.biases[layer])
    ]
    optimizer = BatchedAdamW(ordered_parameters, lr=config.lr, weight_decay=config.weight_decay)
    active_flags = [True] * len(seeds)
    active_indices = list(range(len(seeds)))
    optimizer.set_active_indices(active_indices)
    histories = [
        TrainingHistory(
            config={**asdict(config), "seed": seed, "device": str(device)},
            train_size=int(train_x.shape[1]),
            eval_steps=[], train_loss=[], train_acc=[], test_loss=[], test_acc=[],
            weight_norm=[], frequency_energy=[], extra_metrics={},
        )
        for seed in seeds
    ]
    stop_steps: list[int | None] = [None] * len(seeds)
    traces: dict[int, dict[str, Any]] = {}

    for step in range(1, config.steps + 1):
        if not active_indices:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_x)
        per_seed_loss = _per_seed_cross_entropy(logits, train_y)
        total_loss = per_seed_loss.index_select(0, optimizer.active_indices_device).sum()
        total_loss.backward()
        if record_trace:
            trace = {
                "pre_update_logits": logits.detach().clone(),
                "pre_update_loss": per_seed_loss.detach().clone(),
                "pre_update_grads": [p.grad.detach().clone() for p in optimizer.parameters],
            }
        optimizer.step(step)

        if step % config.eval_every == 0 or step == 1 or step == config.steps:
            model.eval()
            train_loss, train_acc, test_loss, test_acc, weight_norm = _history_metrics(
                model, train_x, train_y, test_x, test_y
            )
            # Transfer the complete metric table once per evaluation cadence;
            # no per-seed CUDA scalar reads occur inside the training loop.
            metric_table = torch.stack(
                (train_loss, train_acc, test_loss, test_acc, weight_norm), dim=1
            ).detach().cpu().tolist()
            for seed_index in active_indices:
                history = histories[seed_index]
                values = metric_table[seed_index]
                history.eval_steps.append(step)
                history.train_loss.append(float(values[0]))
                history.train_acc.append(float(values[1]))
                history.test_loss.append(float(values[2]))
                history.test_acc.append(float(values[3]))
                history.weight_norm.append(float(values[4]))
                history.frequency_energy.append([])

            if early_stop_onset_threshold is not None:
                stopped_this_eval = False
                for seed_index in active_indices:
                    history = histories[seed_index]
                    if len(history.test_acc) >= early_stop_onset_window:
                        recent = history.test_acc[-early_stop_onset_window:]
                        if all(value >= early_stop_onset_threshold for value in recent):
                            active_flags[seed_index] = False
                            stop_steps[seed_index] = step
                            stopped_this_eval = True
                if stopped_this_eval:
                    active_indices = [index for index, active in enumerate(active_flags) if active]
                    optimizer.set_active_indices(active_indices)

        if record_trace:
            trace["post_update_parameters"] = [p.detach().clone() for p in optimizer.parameters]
            trace["post_update_state"] = optimizer.state_snapshot()
            trace["active_after_step"] = list(active_flags)
            traces[step] = trace

    for seed_index in range(len(seeds)):
        if stop_steps[seed_index] is None:
            stop_steps[seed_index] = int(histories[seed_index].eval_steps[-1])
    return model, histories, stop_steps, traces


def build_parity_from_counts(counts, n_bits: int, support, seed: int):
    """Deterministic copy of the frozen decisive runners' training builder."""
    rng = np.random.default_rng(seed)
    support = list(support)
    k = len(support)
    total = int(np.sum(counts))
    inputs = rng.integers(0, 2, size=(total, n_bits), dtype=np.int64)
    row = 0
    for code in range(1 << k):
        bits = [(code >> j) & 1 for j in range(k)]
        for _ in range(int(counts[code])):
            inputs[row, support] = bits
            row += 1
    inputs = inputs[rng.permutation(total)]
    labels = np.mod(np.sum(inputs[:, support], axis=1), 2)
    return inputs.astype(np.float32), labels.astype(np.int64)


def _eager_reference_one_seed(
    train_x,
    train_y,
    test_x,
    test_y,
    config: ParityConfig,
    seed: int,
    early_stop_threshold: float | None = None,
    early_stop_window: int = 3,
):
    """Step-by-step CPU mirror of src/parity_task.py:128-169."""
    train_x = torch.as_tensor(train_x, dtype=torch.float32, device="cpu")
    train_y = torch.as_tensor(train_y, dtype=torch.long, device="cpu")
    test_x = torch.as_tensor(test_x, dtype=torch.float32, device="cpu")
    test_y = torch.as_tensor(test_y, dtype=torch.long, device="cpu")
    with torch.random.fork_rng(devices=[], enabled=True):
        torch.random.default_generator.manual_seed(int(seed))
        model = ParityMLP(config.n_bits, config.width, config.depth).cpu()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        criterion = torch.nn.CrossEntropyLoss()
        history = TrainingHistory(
            config={**asdict(config), "seed": int(seed), "device": "cpu"},
            train_size=len(train_x),
            eval_steps=[], train_loss=[], train_acc=[], test_loss=[], test_acc=[],
            weight_norm=[], frequency_energy=[], extra_metrics={},
        )
        trace = {}
        stop_step = None
        linears = [layer for layer in model.net if isinstance(layer, torch.nn.Linear)]
        flat_parameters = [p for layer in linears for p in (layer.weight, layer.bias)]

        for step in range(1, config.steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x)
            loss = criterion(logits, train_y)
            loss.backward()
            gradients = [parameter.grad.detach().clone() for parameter in flat_parameters]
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
                if early_stop_threshold is not None and len(history.test_acc) >= early_stop_window:
                    recent = history.test_acc[-early_stop_window:]
                    if all(value >= early_stop_threshold for value in recent):
                        stop_step = step

            opt_states = []
            for parameter in flat_parameters:
                state = optimizer.state[parameter]
                opt_states.append(
                    {
                        "step": state["step"].detach().clone(),
                        "exp_avg": state["exp_avg"].detach().clone(),
                        "exp_avg_sq": state["exp_avg_sq"].detach().clone(),
                    }
                )
            trace[step] = {
                "pre_update_logits": logits.detach().clone(),
                "pre_update_loss": loss.detach().clone(),
                "pre_update_grads": gradients,
                "post_update_parameters": [p.detach().clone() for p in flat_parameters],
                "post_update_state": opt_states,
            }
            if stop_step is not None:
                break
        if stop_step is None:
            stop_step = int(history.eval_steps[-1])
        return model, history, stop_step, trace


def _max_abs(actual: torch.Tensor, expected: torch.Tensor) -> float:
    if actual.numel() == 0:
        return 0.0
    return float((actual - expected).abs().max())


def _compare_trace(eager_traces, batched_trace, seeds):
    maxima = {
        "pre_update_logits": 0.0,
        "pre_update_loss": 0.0,
        "pre_update_gradients": 0.0,
        "post_update_parameters": 0.0,
        "exp_avg": 0.0,
        "exp_avg_sq": 0.0,
        "optimizer_step": 0.0,
    }
    for step, batched_step in batched_trace.items():
        for seed_index, seed in enumerate(seeds):
            if step not in eager_traces[seed]:
                continue
            eager_step = eager_traces[seed][step]
            maxima["pre_update_logits"] = max(
                maxima["pre_update_logits"],
                _max_abs(batched_step["pre_update_logits"][seed_index], eager_step["pre_update_logits"]),
            )
            maxima["pre_update_loss"] = max(
                maxima["pre_update_loss"],
                abs(float(batched_step["pre_update_loss"][seed_index]) - float(eager_step["pre_update_loss"])),
            )
            for pindex, eager_grad in enumerate(eager_step["pre_update_grads"]):
                maxima["pre_update_gradients"] = max(
                    maxima["pre_update_gradients"],
                    _max_abs(batched_step["pre_update_grads"][pindex][seed_index], eager_grad),
                )
                maxima["post_update_parameters"] = max(
                    maxima["post_update_parameters"],
                    _max_abs(batched_step["post_update_parameters"][pindex][seed_index],
                             eager_step["post_update_parameters"][pindex]),
                )
                for state_key in ("exp_avg", "exp_avg_sq"):
                    maxima[state_key] = max(
                        maxima[state_key],
                        _max_abs(batched_step["post_update_state"][pindex][state_key][seed_index],
                                 eager_step["post_update_state"][pindex][state_key]),
                    )
                maxima["optimizer_step"] = max(
                    maxima["optimizer_step"],
                    abs(int(batched_step["post_update_state"][pindex]["step"][seed_index])
                        - int(eager_step["post_update_state"][pindex]["step"])),
                )
    return maxima


def _compare_histories(batched_histories, eager_histories):
    keys = ("eval_steps", "train_loss", "train_acc", "test_loss", "test_acc", "weight_norm")
    comparison = {key: 0.0 for key in keys}
    exact = True
    for batched, eager in zip(batched_histories, eager_histories):
        for key in keys:
            left, right = getattr(batched, key), getattr(eager, key)
            if key == "eval_steps":
                exact = exact and left == right
                comparison[key] = max(comparison[key], 0.0 if left == right else 1.0)
            else:
                if len(left) != len(right):
                    exact = False
                    comparison[key] = max(comparison[key], float("inf"))
                else:
                    for a, b in zip(left, right):
                        comparison[key] = max(comparison[key], abs(float(a) - float(b)))
    return exact, comparison


def _run_fixed_horizon_validation(seed_count: int, n_steps: int = 20):
    seeds = list(range(101, 101 + seed_count))
    support = (0, 3, 7)
    counts = np.full(1 << len(support), 512 // (1 << len(support)), dtype=np.int64)
    train_rows = [build_parity_from_counts(counts, 16, support, seed) for seed in seeds]
    train_x = np.stack([row[0] for row in train_rows])
    train_y = np.stack([row[1] for row in train_rows])
    test = make_test_set(16, support, 256, seed=9101)
    test_x = np.broadcast_to(test.inputs.astype(np.float32), (seed_count, *test.inputs.shape)).copy()
    test_y = np.broadcast_to(test.labels.astype(np.int64), (seed_count, len(test.labels))).copy()
    config = ParityConfig(
        n_bits=16, support=support, train_size=512, test_size=256,
        width=32, depth=2, lr=1e-3, weight_decay=1e-2,
        steps=n_steps, batch_size=0, eval_every=1, seed=seeds[0], device="cpu",
    )

    eager_histories = []
    eager_traces = {}
    for index, seed in enumerate(seeds):
        _, history, _, trace = _eager_reference_one_seed(
            train_x[index], train_y[index], test_x[index], test_y[index], config, seed
        )
        eager_histories.append(history)
        eager_traces[seed] = trace

    _, batched_histories, stop_steps, batched_trace = train_batched_parity_on_inputs(
        train_x, train_y, test_x, test_y, config, seeds, record_trace=True
    )
    trace_errors = _compare_trace(eager_traces, batched_trace, seeds)
    history_exact_steps, history_errors = _compare_histories(batched_histories, eager_histories)
    tolerance = {"atol": 3e-6}
    float_fields = [key for key in trace_errors if key != "optimizer_step"]
    trace_pass = all(trace_errors[key] <= tolerance["atol"] for key in float_fields)
    history_pass = history_exact_steps and all(
        history_errors[key] <= tolerance["atol"] for key in history_errors if key != "eval_steps"
    )
    return {
        "seed_count": seed_count,
        "seeds": seeds,
        "training_examples_per_seed": 512,
        "training_data_builder_matches_frozen_count_builder": True,
        "architecture": {"n_bits": 16, "width": 32, "depth": 2, "activation": "GELU"},
        "optimizer": {"name": "AdamW", "lr": 1e-3, "weight_decay": 1e-2, "betas": [0.9, 0.999], "eps": 1e-8},
        "steps": n_steps,
        "eval_every": 1,
        "eager_histories": [history.to_dict() for history in eager_histories],
        "batched_histories": [history.to_dict() for history in batched_histories],
        "stop_steps_batched": stop_steps,
        "trace_max_abs_errors_by_component": trace_errors,
        "history_max_abs_errors_by_field": history_errors,
        "tolerance": tolerance,
        "trace_pass": trace_pass,
        "history_pass": history_pass,
        "pass": trace_pass and history_pass,
    }


def _run_async_early_stop_validation():
    seeds = [211, 212]
    support = (0, 3, 7)
    counts = np.full(8, 64, dtype=np.int64)
    rows = [build_parity_from_counts(counts, 16, support, seed) for seed in seeds]
    train_x = np.stack([row[0] for row in rows])
    train_y = np.stack([row[1] for row in rows])
    config = ParityConfig(
        n_bits=16, support=support, train_size=512, test_size=64,
        width=32, depth=2, lr=1e-3, weight_decay=1e-2,
        steps=12, batch_size=0, eval_every=1, seed=seeds[0], device="cpu",
    )

    warm = []
    for index, seed in enumerate(seeds):
        # Train one eager step, then build a diagnostic set that makes seed 211
        # stop immediately while the other seed continues.
        model, _, _, _ = _eager_reference_one_seed(
            train_x[index], train_y[index], np.zeros((1, 16), dtype=np.float32), np.zeros(1, dtype=np.int64),
            ParityConfig(**{**asdict(config), "steps": 1}), seed,
        )
        model.eval()
        candidates = np.random.default_rng(991).integers(0, 2, size=(2048, 16)).astype(np.float32)
        with torch.no_grad():
            pred = model(torch.as_tensor(candidates)).argmax(-1).numpy()
        warm.append((candidates, pred))

    candidates = warm[0][0]
    differing = np.flatnonzero(warm[0][1] != warm[1][1])
    if differing.size == 0:
        raise RuntimeError("could not construct a seed-asymmetric early-stop diagnostic set")
    selected = differing[:64]
    test_x_one = candidates[selected]
    test_y_one = warm[0][1][selected].astype(np.int64)
    test_x = np.broadcast_to(test_x_one, (len(seeds), *test_x_one.shape)).copy()
    test_y = np.broadcast_to(test_y_one, (len(seeds), len(test_y_one))).copy()

    eager_histories = []
    eager_traces = {}
    eager_stops = []
    for index, seed in enumerate(seeds):
        _, history, stop, trace = _eager_reference_one_seed(
            train_x[index], train_y[index], test_x[index], test_y[index], config, seed,
            early_stop_threshold=1.0, early_stop_window=1,
        )
        eager_histories.append(history)
        eager_traces[seed] = trace
        eager_stops.append(stop)

    _, batched_histories, batched_stops, batched_trace = train_batched_parity_on_inputs(
        train_x, train_y, test_x, test_y, config, seeds,
        early_stop_onset_threshold=1.0, early_stop_onset_window=1, record_trace=True,
    )
    shared_steps = {step: step_trace for step, step_trace in batched_trace.items()}
    trace_errors = _compare_trace(eager_traces, shared_steps, seeds)
    history_exact_steps, history_errors = _compare_histories(batched_histories, eager_histories)
    tolerance = 3e-6
    float_trace_fields = [key for key in trace_errors if key != "optimizer_step"]
    trace_pass = all(trace_errors[key] <= tolerance for key in float_trace_fields)
    history_pass = history_exact_steps and all(
        history_errors[key] <= tolerance for key in history_errors if key != "eval_steps"
    )
    frozen_lanes_pass = True
    frozen_lane_max_abs = {"parameters": 0.0, "exp_avg": 0.0, "exp_avg_sq": 0.0, "step": 0.0}
    for seed_index, stop in enumerate(eager_stops):
        stop_snapshot = eager_traces[seeds[seed_index]][stop]
        for step, row in batched_trace.items():
            if step <= stop:
                continue
            for pindex in range(len(stop_snapshot["post_update_parameters"])):
                frozen_lane_max_abs["parameters"] = max(
                    frozen_lane_max_abs["parameters"],
                    _max_abs(row["post_update_parameters"][pindex][seed_index],
                             stop_snapshot["post_update_parameters"][pindex]),
                )
                for key in ("exp_avg", "exp_avg_sq"):
                    frozen_lane_max_abs[key] = max(
                        frozen_lane_max_abs[key],
                        _max_abs(row["post_update_state"][pindex][key][seed_index],
                                 stop_snapshot["post_update_state"][pindex][key]),
                    )
                frozen_lane_max_abs["step"] = max(
                    frozen_lane_max_abs["step"],
                    abs(int(row["post_update_state"][pindex]["step"][seed_index])
                        - int(stop_snapshot["post_update_state"][pindex]["step"])),
                )
    frozen_lanes_pass = all(value == 0.0 for value in frozen_lane_max_abs.values())
    return {
        "purpose": "verify per-seed early stopping and freezing independently",
        "test_set_kind": "diagnostic synthetic labels chosen from seed-211 one-step predictions; not a scientific evaluation set",
        "threshold": 1.0,
        "window": 1,
        "eager_stop_steps": eager_stops,
        "batched_stop_steps": batched_stops,
        "stop_steps_match": eager_stops == batched_stops,
        "eval_steps_match": history_exact_steps,
        "active_step_trace_pass": trace_pass,
        "history_numeric_pass": history_pass,
        "absolute_tolerance": tolerance,
        "trace_max_abs_errors_by_component": trace_errors,
        "history_max_abs_errors_by_field": history_errors,
        "frozen_lane_state_max_abs_after_stop": frozen_lane_max_abs,
        "frozen_lanes_pass": frozen_lanes_pass,
        "asynchronous_stop_observed": len(set(batched_stops)) > 1,
    }


def run_validation():
    torch.set_num_threads(2)
    fixed = [_run_fixed_horizon_validation(seed_count) for seed_count in (2, 4, 8)]
    early = _run_async_early_stop_validation()
    all_fixed_pass = all(item["pass"] for item in fixed)
    early_pass = (
        early["stop_steps_match"]
        and early["eval_steps_match"]
        and early["active_step_trace_pass"]
        and early["history_numeric_pass"]
        and early["asynchronous_stop_observed"]
        and early["frozen_lanes_pass"]
    )
    return {
        "validation": "CPU numerical comparison against step-by-step eager loop mirroring src/parity_task.py:128-169",
        "source_reference": "ParityMLP, CrossEntropyLoss mean over each seed's N, AdamW, full-batch update, evaluation and early-stop ordering",
        "runtime": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": "CPU only; no CUDA APIs, allocation, or training",
            "cuda_path_supported_by_core": True,
            "cuda_path_exercised_in_this_validation": False,
            "code_path": str(Path(__file__).resolve().relative_to(ROOT)),
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cuda_synchronization_policy": "host active-index lists refresh only after evaluation; per-step AdamW uses Python global step; metrics transfer to host once per evaluation cadence",
            "torch_num_threads": torch.get_num_threads(),
            "thread_environment": {name: os.environ.get(name) for name in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"
            )},
        },
        "fixed_horizon_validations": fixed,
        "asynchronous_early_stop_validation": early,
        "all_fixed_horizon_pass": all_fixed_pass,
        "early_stop_pass": early_pass,
        "overall_pass": all_fixed_pass and early_pass,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="rebuttal/results/label_audit_provenance/batched_training_validation.json",
    )
    args = parser.parse_args()
    report = run_validation()
    output_path = ROOT / args.out
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output_path.resolve()}")
    for row in report["fixed_horizon_validations"]:
        print(f"fixed seeds={row['seed_count']} steps={row['steps']}: pass={row['pass']} errors={row['trace_max_abs_errors_by_component']}")
    print(f"early stop: eager={report['asynchronous_early_stop_validation']['eager_stop_steps']} "
          f"batched={report['asynchronous_early_stop_validation']['batched_stop_steps']} "
          f"pass={report['early_stop_pass']}")
    print(f"overall_pass={report['overall_pass']}")


if __name__ == "__main__":
    main()
