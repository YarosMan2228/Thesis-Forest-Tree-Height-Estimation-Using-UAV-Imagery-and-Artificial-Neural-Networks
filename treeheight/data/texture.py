"""Coarsening of the image texture (journals 491, 500).

A patch area-averaged by ``factor`` and brought back to its size bilinearly shows the texture a camera with a ``factor``
times larger ground pixel would give (0.25 m for a factor of 2.5 at the 0.10 m of the model) - the difference that made
every model fail on the Latvian pairs rendered from the 0.25 m orthophoto (diagnostic D-L1).  Used as a training
augmentation (``data.texture_aug_prob``, ``data.texture_aug_max``) and as a fixed coarsening for an evaluation
(``data.texture_eval_factor``); both patches of a pair always get the same factor.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def coarsen(patch: torch.Tensor, factor: float) -> torch.Tensor:
    """(C, H, W) patch -> area average to (H / factor, W / factor), then bilinear back to (H, W); dtype kept."""
    if factor <= 1.0:
        return patch
    c, h, w = patch.shape
    x = patch.float()[None]
    small = F.interpolate(x, size=(max(1, round(h / factor)), max(1, round(w / factor))), mode="area")
    back = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)[0]
    return back.to(patch.dtype) if patch.dtype.is_floating_point else back.round().clamp(0, 255).to(patch.dtype)
