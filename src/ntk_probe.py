"""Empirical NTK probe for the lazy/rich rebuttal (reviewer W2).

The theory (Sec. theory) linearizes training: the data-fit Hessian is the design
Gram, and its minimum eigenvalue ``Excite`` sets the slow-mode rate. A reviewer
correctly notes this is a *lazy* (frozen-feature) statement, while grokking is
plausibly a *lazy->rich* transition (Kumar et al., 2024). If features move, why
should a frozen-kernel eigenvalue rank onsets?

This module measures the empirical NTK along real training so we can make the
honest two-part statement instead of hand-waving:

  1. RICH IS REAL.  Kernel-target alignment (KTA) rises and the NTK drifts far
     from init -- the network does not stay lazy.
  2. THE EARLY KERNEL STILL SETS THE CLOCK.  The generalizing-subspace
     conditioning of the *early* empirical NTK (a) tracks the training-free
     Walsh ``Excite`` and (b) rank-predicts the onset step. The lazy quantity is
     an early-time scheduler of the rich transition, not a claim that dynamics
     remain lazy.

Definitions
-----------
margin f(x) = logit_1(x) - logit_0(x)  (scalar output for a 2-class head).
Empirical NTK  K_t[i,j] = <grad_w f(x_i), grad_w f(x_j)>  on the train inputs.
KTA(t) = <K_t, y y^T>_F / (||K_t||_F ||y y^T||_F),  y in {+1,-1}.
NTK drift(t) = ||K_t - K_0||_F / ||K_0||_F.
Generalizing subspace = column span of the normalized support-Walsh design W.
NTK-Excite(t) = lambda_min( Q^T (K_t / mean_diag(K_t)) Q ),  Q = orthobasis(W).
The trace normalization removes overall kernel scale so we compare *conditioning*
across compositions, exactly as the training-free Excite is scale-normalized.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, jacrev, vmap

from src.parity_conditioning import walsh_design_matrix
from src.parity_task import ParityMLP


def _margin_fn(model: nn.Module, params: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Scalar margin logit_1 - logit_0 for a single input row (for jacrev)."""
    out = functional_call(model, params, (x.unsqueeze(0),))
    return out[0, 1] - out[0, 0]


def empirical_ntk(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """n x n empirical NTK of the margin on ``inputs`` (n x d), on ``inputs.device``.

    Uses per-sample Jacobians via jacrev+vmap, then K = J J^T. At parity scale
    (n<=512, P~1.8e4) the n x P Jacobian is a few tens of MB -- cheap on GPU.
    """
    params = {k: v.detach() for k, v in model.named_parameters()}
    jac = jacrev(lambda p, x: _margin_fn(model, p, x), argnums=0)
    per_sample = vmap(jac, in_dims=(None, 0))(params, inputs)  # dict of (n, *param_shape)
    flat = torch.cat([g.reshape(inputs.shape[0], -1) for g in per_sample.values()], dim=1)
    return flat @ flat.T


def _ortho_basis_from_walsh(inputs_np: np.ndarray, support: tuple[int, ...], device) -> torch.Tensor:
    """Orthonormal basis Q (n x m) of the generalizing-subspace column span."""
    w = walsh_design_matrix(inputs_np, support, normalize=True)  # (n, 2^k - 1)
    q, _ = np.linalg.qr(w)
    return torch.tensor(q, dtype=torch.float64, device=device)


@dataclass
class NTKSnapshot:
    step: int
    kta: float
    ntk_drift: float
    ntk_excite: float          # lambda_min of trace-normalized projected kernel
    ntk_cond_number: float     # lambda_max / lambda_min of projected kernel
    test_acc: float
    train_acc: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "step": self.step, "kta": self.kta, "ntk_drift": self.ntk_drift,
            "ntk_excite": self.ntk_excite, "ntk_cond_number": self.ntk_cond_number,
            "test_acc": self.test_acc, "train_acc": self.train_acc,
        }


@dataclass
class NTKTrajectory:
    support: tuple[int, ...]
    skew: float
    seed: int
    train_free_excite: float           # training-free Walsh Excite = parity_conditioning
    coverage: float
    snapshots: list[NTKSnapshot] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "support": list(self.support), "skew": self.skew, "seed": self.seed,
            "train_free_excite": self.train_free_excite, "coverage": self.coverage,
            "snapshots": [s.to_dict() for s in self.snapshots],
        }


def _projected_kernel_spectrum(K: torch.Tensor, Q: torch.Tensor) -> tuple[float, float]:
    """(lambda_min of trace-normalized Q^T K Q, condition number)."""
    Kd = K.double()
    scale = torch.diagonal(Kd).mean().clamp_min(1e-30)
    proj = Q.T @ (Kd / scale) @ Q
    proj = 0.5 * (proj + proj.T)
    eig = torch.linalg.eigvalsh(proj)
    lmin = float(eig[0].clamp_min(0).item())
    lmax = float(eig[-1].item())
    cond = lmax / max(lmin, 1e-12)
    return lmin, cond


def probe_ntk_trajectory(
    train_inputs: np.ndarray,
    train_labels: np.ndarray,
    test_inputs: np.ndarray,
    test_labels: np.ndarray,
    support: tuple[int, ...],
    *,
    train_free_excite: float,
    coverage: float,
    skew: float,
    seed: int,
    n_bits: int = 16,
    width: int = 128,
    depth: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    steps: int = 3000,
    checkpoints: tuple[int, ...] = (0, 25, 50, 100, 200, 400, 800, 1600, 3000),
    device: str = "cuda",
) -> NTKTrajectory:
    """Train one composition (AdamW full-batch, matching the main recipe) and
    snapshot the empirical NTK at ``checkpoints``."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr = torch.tensor(train_inputs, dtype=torch.float32, device=dev)
    ytr = torch.tensor(train_labels, dtype=torch.long, device=dev)
    Xte = torch.tensor(test_inputs, dtype=torch.float32, device=dev)
    yte = torch.tensor(test_labels, dtype=torch.long, device=dev)
    y_signed = torch.tensor(np.where(train_labels > 0, 1.0, -1.0), dtype=torch.float64, device=dev)
    yyT = torch.outer(y_signed, y_signed)
    yyT_norm = torch.linalg.norm(yyT)

    Q = _ortho_basis_from_walsh(train_inputs, support, dev)

    model = ParityMLP(n_bits, width, depth).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()

    traj = NTKTrajectory(support, float(skew), int(seed), float(train_free_excite), float(coverage))
    K0: torch.Tensor | None = None
    ckpts = sorted(set(checkpoints) | {0})

    def snapshot(step: int) -> None:
        nonlocal K0
        model.eval()
        K = empirical_ntk(model, Xtr).double()
        if K0 is None and step == 0:
            K0 = K.clone()
        drift = float((torch.linalg.norm(K - K0) / torch.linalg.norm(K0)).item()) if K0 is not None else 0.0
        kta = float((torch.sum(K * yyT) / (torch.linalg.norm(K) * yyT_norm)).item())
        exc, cond = _projected_kernel_spectrum(K, Q)
        with torch.no_grad():
            tr_acc = float((model(Xtr).argmax(-1) == ytr).float().mean().item())
            te_acc = float((model(Xte).argmax(-1) == yte).float().mean().item())
        traj.snapshots.append(NTKSnapshot(step, kta, drift, exc, cond, te_acc, tr_acc))

    if 0 in ckpts:
        snapshot(0)
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = crit(model(Xtr), ytr)
        loss.backward()
        opt.step()
        if step in ckpts:
            snapshot(step)
    return traj
