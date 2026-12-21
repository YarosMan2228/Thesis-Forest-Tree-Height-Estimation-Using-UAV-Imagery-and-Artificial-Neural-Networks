"""Mixture-of-Laplace (MoL) height loss with a per-tree confidence (A4; SEA-RAFT Sec. 3.2, eq. 2; journal 188).

SEA-RAFT observes that ambiguous pixels dominate an L1 loss and fits, per pixel, a mixture of two Laplace densities:
a narrow one with a fixed scale (b1 = 1 px, "ordinary" pixels, so the loss stays ~L1 where it matters) and a wide one
whose log-scale beta2 the network predicts ("ambiguous" pixels, whose error is written off to the wide component):

    MixLap(x; alpha, 0, beta2, mu) = alpha * Lap(x; mu, b=1) + (1 - alpha) * Lap(x; mu, b=exp(beta2)),
    L = -log MixLap(target; alpha, 0, beta2, pred).

Our adaptation is scalar, per tree: the fixed scale is ``unit_m`` metres (1 m ~ the label floor, results_harv.md B8),
alpha and beta2 come from a small head on the gate input, beta2 is clamped to [0, beta_max] (SEA-RAFT uses [0, 10] px;
in metres exp(4) = 55 m is already "no idea").  The expected absolute error under the mixture,
``sigma = alpha * unit + (1 - alpha) * exp(beta2) * unit``, is the per-tree confidence used at inference (rejection curves,
1/sigma^2-weighted averaging over frame pairs).  A single free Laplace and a Gaussian mixture were both worse than L1 in
SEA-RAFT's ablation (Tab. 4, p. 13), so only this form is implemented.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor


def mol_params(raw: Tensor, beta_max: float = 4.0) -> tuple[Tensor, Tensor]:
    """raw (B, 2) head output -> (alpha in (0, 1), beta2 in [0, beta_max])."""
    alpha = torch.sigmoid(raw[:, 0])
    beta2 = raw[:, 1].clamp(min=0.0, max=float(beta_max))
    return alpha, beta2


def mol_sigma(alpha: Tensor, beta2: Tensor, unit_m: float = 1.0) -> Tensor:
    """Expected |error| in metres under the mixture (E|x - mu| of a Laplace with scale b is b)."""
    return unit_m * (alpha + (1.0 - alpha) * torch.exp(beta2))


def mol_nll(pred: Tensor, target: Tensor, alpha: Tensor, beta2: Tensor, unit_m: float = 1.0, weights: Tensor | None = None) -> Tensor:
    """-log MixLap(target; alpha, 0, beta2, pred) in units of ``unit_m`` (SEA-RAFT eq. 2, one dimension), mean over trees."""
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {tuple(pred.shape)} vs {tuple(target.shape)}")
    e = (pred - target).abs() / unit_m
    log_narrow = torch.log(alpha.clamp(min=1e-6)) - e - math.log(2.0)  # log[alpha * Lap(e; b=1)]
    log_wide = torch.log((1.0 - alpha).clamp(min=1e-6)) - e * torch.exp(-beta2) - beta2 - math.log(2.0)  # log[(1-alpha) * Lap(e; b=e^beta2)]
    nll = -torch.logaddexp(log_narrow, log_wide)
    if weights is None:
        return nll.mean()
    return (nll * weights).sum() / weights.sum().clamp(min=1e-6)
