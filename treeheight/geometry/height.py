"""Stage 3 - height inference:  h = z1 - z0  (thesis 3.1, 4.7.4).

* ``height_map_from_disparity`` converts the network disparity map to a metric
  height-above-ground map with a :class:`ScaleCalibration` (optionally with
  per-sample altitude / baseline / GSD tensors).
* ``extract_z1_z0`` takes, for every sample of the batch, the 99th percentile of
  the height map inside the crown bounding box (z1, crown apex) and the median of
  the height map in a ring around the bounding box (z0, local ground).
* ``tree_height`` = z1 - z0.

All operations are differentiable in PyTorch, so the BerHu loss on ``h`` trains
the disparity head end-to-end (thesis 4.7.5).
"""
from __future__ import annotations

import torch
from torch import Tensor

from .calib import ScaleCalibration


def height_map_from_disparity(
    disp: Tensor, calib: ScaleCalibration, altitude_m=None, baseline_m=None, gsd_m=None, offset_px=None
) -> Tensor:
    """disp: (B,1,H,W) pixels -> (B,1,H,W) metres above local ground.

    ``offset_px`` (scalar or (B,) tensor) is the pre-shift of the patch-B window along the
    baseline applied at extraction time; the physical disparity is ``disp + offset_px``.
    """
    if disp.dim() != 4 or disp.shape[1] != 1:
        raise ValueError(f"expected disparity of shape (B,1,H,W), got {tuple(disp.shape)}")
    if offset_px is not None:
        off = torch.as_tensor(offset_px, device=disp.device, dtype=disp.dtype)
        disp = disp + (off.view(-1, 1, 1, 1) if off.dim() > 0 else off)
    return calib.disparity_to_height(disp, altitude_m=altitude_m, baseline_m=baseline_m, gsd_m=gsd_m)


def region_masks(
    bbox_px: Tensor,
    height: int,
    width: int,
    *,
    z1_region: str = "bbox",
    top_fraction: float = 0.4,
    ring_px: int = 16,
    crown_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Boolean masks (B,1,H,W) for the crown-top region and the ground ring.

    bbox_px: (B,4) float tensor  x0, y0, x1, y1  in patch pixel coordinates.
    z1_region: ``bbox`` (whole box, like the NEON label definition) or
               ``top_rows`` (upper ``top_fraction`` of the box rows, thesis 4.7.4).
    crown_mask: optional (B,1,H,W) bool mask of crown pixels to exclude from the ring.
    """
    b = bbox_px.shape[0]
    device = bbox_px.device
    ys = torch.arange(height, device=device).view(1, 1, height, 1).float()
    xs = torch.arange(width, device=device).view(1, 1, 1, width).float()
    x0 = bbox_px[:, 0].view(b, 1, 1, 1)
    y0 = bbox_px[:, 1].view(b, 1, 1, 1)
    x1 = bbox_px[:, 2].view(b, 1, 1, 1)
    y1 = bbox_px[:, 3].view(b, 1, 1, 1)

    inside = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
    if z1_region == "bbox":
        top = inside
    elif z1_region == "top_rows":
        y_cut = y0 + top_fraction * (y1 - y0)
        top = inside & (ys <= y_cut)
    else:
        raise ValueError(f"unknown z1_region {z1_region!r}")

    ring_outer = (xs >= x0 - ring_px) & (xs <= x1 + ring_px) & (ys >= y0 - ring_px) & (ys <= y1 + ring_px)
    ring = ring_outer & ~inside
    if crown_mask is not None:
        ring = ring & ~crown_mask.bool()

    # guarantee non-empty masks (boxes touching the patch border): fall back to the box / its complement
    empty_top = top.flatten(1).sum(1) == 0
    if bool(empty_top.any()):
        top = torch.where(empty_top.view(b, 1, 1, 1), inside, top)
    empty_ring = ring.flatten(1).sum(1) == 0
    if bool(empty_ring.any()):
        fallback = ~inside
        no_outside = fallback.flatten(1).sum(1) == 0  # box covers the whole patch: use the patch border
        if bool(no_outside.any()):
            border = ~((xs >= ring_px) & (xs <= width - 1 - ring_px) & (ys >= ring_px) & (ys <= height - 1 - ring_px))
            fallback = torch.where(no_outside.view(b, 1, 1, 1), border.expand(b, 1, height, width), fallback)
        ring = torch.where(empty_ring.view(b, 1, 1, 1), fallback, ring)
    return top, ring


def extract_z1_z0(
    height_map: Tensor,
    bbox_px: Tensor,
    *,
    z1_region: str = "bbox",
    top_fraction: float = 0.4,
    top_percentile: float = 99.0,
    ring_px: int = 16,
    crown_mask: Tensor | None = None,
    z0_mode: str = "ring_median",
    ring_percentile: float = 10.0,
) -> tuple[Tensor, Tensor]:
    """Return (z1, z0), each of shape (B,), in metres.

    z0_mode: ``ring_median`` (thesis), ``ring_percentile`` (low percentile of the ring, closed canopies) or
    ``zero`` (terrain already removed by DTM orthorectification: z0 = 0, h = z1).
    """
    if height_map.dim() != 4 or height_map.shape[1] != 1:
        raise ValueError("height_map must be (B,1,H,W)")
    if z0_mode not in ("ring_median", "ring_percentile", "zero"):
        raise ValueError(f"unknown z0_mode {z0_mode!r}")
    b, _, h, w = height_map.shape
    top, ring = region_masks(
        bbox_px, h, w, z1_region=z1_region, top_fraction=top_fraction, ring_px=ring_px, crown_mask=crown_mask
    )
    q = top_percentile / 100.0
    q0 = ring_percentile / 100.0
    z1 = []
    z0 = []
    for i in range(b):
        vals_top = height_map[i, 0][top[i, 0]]
        z1.append(torch.quantile(vals_top.float(), q))
        if z0_mode == "zero":
            z0.append(torch.zeros((), device=height_map.device, dtype=torch.float32))
            continue
        vals_ring = height_map[i, 0][ring[i, 0]].float()
        z0.append(torch.median(vals_ring) if z0_mode == "ring_median" else torch.quantile(vals_ring, q0))
    return torch.stack(z1), torch.stack(z0)


def tree_height(
    disp: Tensor,
    bbox_px: Tensor,
    calib: ScaleCalibration,
    *,
    z1_region: str = "bbox",
    top_fraction: float = 0.4,
    top_percentile: float = 99.0,
    ring_px: int = 16,
    crown_mask: Tensor | None = None,
    altitude_m=None,
    baseline_m=None,
    gsd_m=None,
    offset_px=None,
    z0_mode: str = "ring_median",
    ring_percentile: float = 10.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Full stage 3: disparity map -> (h, z1, z0) with h = z1 - z0, shapes (B,)."""
    hm = height_map_from_disparity(
        disp, calib, altitude_m=altitude_m, baseline_m=baseline_m, gsd_m=gsd_m, offset_px=offset_px
    )
    z1, z0 = extract_z1_z0(
        hm,
        bbox_px,
        z1_region=z1_region,
        top_fraction=top_fraction,
        top_percentile=top_percentile,
        ring_px=ring_px,
        crown_mask=crown_mask,
        z0_mode=z0_mode,
        ring_percentile=ring_percentile,
    )
    return z1 - z0, z1, z0
