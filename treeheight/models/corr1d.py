"""One-dimensional correlation pyramid for the disparity head (RAFT-Stereo formulation).

For every pixel (y, x1) of feature map 1 the correlation with every pixel (y, x2)
of the *same row* of feature map 2 is computed, giving a (B*H*W, 1, 1, W) volume.
The volume is average-pooled along x2 to build a pyramid, and ``index_pyramid``
samples a window of ``2*radius+1`` values around the current match hypothesis
``x2 = x1 - d`` at every level (thesis 4.7.3: "one-dimensional correlation volume
along the horizontal axis").
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ._utils import grid_sample


class Corr1DBlock(nn.Module):
    def __init__(self, *, num_levels: int = 4, radius: int = 4):
        super().__init__()
        self.num_levels = num_levels
        self.radius = radius
        self.out_channels = num_levels * (2 * radius + 1)
        self.corr_pyramid: list[Tensor] = []

    def build_pyramid(self, fmap1: Tensor, fmap2: Tensor) -> None:
        if fmap1.shape != fmap2.shape:
            raise ValueError("feature maps must have the same shape")
        b, c, h, w = fmap1.shape
        min_w = 2 * 2 ** (self.num_levels - 1)
        if w < min_w:
            raise ValueError(f"feature map width {w} too small for {self.num_levels} pyramid levels (need >= {min_w})")
        f1 = fmap1.permute(0, 2, 3, 1)  # (b, h, w, c)
        f2 = fmap2.permute(0, 2, 1, 3)  # (b, h, c, w)
        corr = torch.matmul(f1, f2) / math.sqrt(c)  # (b, h, w1, w2)
        corr = corr.reshape(b * h * w, 1, 1, w)
        self.corr_pyramid = [corr]
        for _ in range(self.num_levels - 1):
            corr = F.avg_pool2d(corr, kernel_size=(1, 2), stride=(1, 2))
            self.corr_pyramid.append(corr)

    def index_pyramid(self, coords_x: Tensor) -> Tensor:
        """coords_x: (B,1,H,W) absolute x-coordinates in feature map 2 -> (B, out_channels, H, W)."""
        if not self.corr_pyramid:
            raise RuntimeError("call build_pyramid() first")
        b, _, h, w = coords_x.shape
        r = self.radius
        dx = torch.linspace(-r, r, 2 * r + 1, device=coords_x.device, dtype=coords_x.dtype).view(1, 1, 2 * r + 1, 1)
        x = coords_x.permute(0, 2, 3, 1).reshape(b * h * w, 1, 1, 1)
        out = []
        for level, corr in enumerate(self.corr_pyramid):
            xl = x / (2**level) + dx  # (bhw, 1, 2r+1, 1)
            grid = torch.cat([xl, torch.zeros_like(xl)], dim=-1)  # (bhw, 1, 2r+1, 2)
            sampled = grid_sample(corr, grid, align_corners=True, mode="bilinear")  # (bhw, 1, 1, 2r+1)
            out.append(sampled.view(b, h, w, -1))
        feats = torch.cat(out, dim=-1).permute(0, 3, 1, 2).contiguous()
        if feats.shape != (b, self.out_channels, h, w):
            raise RuntimeError(f"unexpected correlation feature shape {tuple(feats.shape)}")
        return feats
