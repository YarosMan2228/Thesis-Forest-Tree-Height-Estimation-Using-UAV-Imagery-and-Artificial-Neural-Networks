"""Small tensor helpers shared by the flow and disparity branches.

``grid_sample`` / ``make_coords_grid`` / ``upsample_flow`` follow the reference
implementations in ``torchvision.models.optical_flow._utils`` (BSD-3 licence) so
that the disparity branch behaves exactly like the torchvision RAFT flow branch.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor


def grid_sample(img: Tensor, absolute_grid: Tensor, mode: str = "bilinear", align_corners: Optional[bool] = None):
    """Same as ``F.grid_sample`` but with absolute pixel coordinates (single-row volumes allowed)."""
    h, w = img.shape[-2:]
    xgrid, ygrid = absolute_grid.split([1, 1], dim=-1)
    xgrid = 2 * xgrid / (w - 1) - 1
    if h > 1:
        ygrid = 2 * ygrid / (h - 1) - 1
    normalized_grid = torch.cat([xgrid, ygrid], dim=-1)
    return F.grid_sample(img, normalized_grid, mode=mode, align_corners=align_corners)


def make_coords_grid(batch_size: int, h: int, w: int, device: torch.device | str = "cpu") -> Tensor:
    """(B,2,h,w) grid with channel 0 = x (column) and channel 1 = y (row)."""
    device = torch.device(device)
    coords = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    coords = torch.stack(coords[::-1], dim=0).float()
    return coords[None].repeat(batch_size, 1, 1, 1)


def upsample_flow(flow: Tensor, up_mask: Optional[Tensor] = None, factor: int = 8) -> Tensor:
    """Upsample a (B,C,h,w) field by ``factor`` (bilinear, or convex combination with ``up_mask``)."""
    batch_size, num_channels, h, w = flow.shape
    new_h, new_w = h * factor, w * factor
    if up_mask is None:
        return factor * F.interpolate(flow, size=(new_h, new_w), mode="bilinear", align_corners=True)
    up_mask = up_mask.view(batch_size, 1, 9, factor, factor, h, w)
    up_mask = torch.softmax(up_mask, dim=2)
    upsampled = F.unfold(factor * flow, kernel_size=3, padding=1).view(batch_size, num_channels, 9, 1, 1, h, w)
    upsampled = torch.sum(up_mask * upsampled, dim=2)
    return upsampled.permute(0, 1, 4, 2, 5, 3).reshape(batch_size, num_channels, new_h, new_w)


def normalize_image(x: Tensor) -> Tensor:
    """[0,1] RGB -> [-1,1] as expected by the torchvision RAFT weights."""
    return (x - 0.5) / 0.5
