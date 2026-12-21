"""Reverse Huber (BerHu) loss (thesis 4.7.5, Irie et al. [17]).

    L(e) = |e|                      if |e| <= c
           (e^2 + c^2) / (2 c)      otherwise
with c = c_factor * max|e| computed per batch (detached).  L1 behaviour for
small residuals avoids the gradient dominance of L2, L2 behaviour for large
residuals keeps the gradient growing with the error.
"""
from __future__ import annotations

import torch
from torch import Tensor


def berhu_loss(pred: Tensor, target: Tensor, c_factor: float = 0.2, reduction: str = "mean") -> Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {tuple(pred.shape)} vs {tuple(target.shape)}")
    err = (pred - target).abs()
    c = (c_factor * err.max()).detach().clamp(min=1e-6)
    quadratic = (err**2 + c**2) / (2 * c)
    loss = torch.where(err <= c, err, quadratic)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def height_bin_weights(target: Tensor, bins, weights) -> Tensor:
    """Per-sample weights from height bins (A3, Illarionova et al. 2022 Eq. 11: tall trees are rare and the plain loss
    lets the network regress them to the mean).  ``bins`` = increasing edges in metres, ``weights`` one per bin
    (len = len(bins) + 1).  Returns ones when bins are empty."""
    if not bins:
        return torch.ones_like(target)
    edges = torch.as_tensor(list(bins), device=target.device, dtype=target.dtype)
    w = torch.as_tensor(list(weights), device=target.device, dtype=target.dtype)
    if w.numel() != edges.numel() + 1:
        raise ValueError(f"height_weights needs {edges.numel() + 1} entries, got {w.numel()}")
    idx = torch.bucketize(target, edges)
    return w[idx]


def weighted_berhu_loss(pred: Tensor, target: Tensor, c_factor: float = 0.2, weights: Tensor | None = None, log_space: bool = False) -> Tensor:
    """BerHu with optional per-sample weights and optional log1p target space (relative error, DA3 Sec. 3.4)."""
    if log_space:
        pred = torch.log1p(pred.clamp(min=0.0))
        target = torch.log1p(target.clamp(min=0.0))
    per = berhu_loss(pred, target, c_factor, reduction="none")
    if weights is None:
        return per.mean()
    return (per * weights).sum() / weights.sum().clamp(min=1e-6)
