"""Photometric reconstruction loss  SSIM + L1  (thesis 4.7.5, Ninan et al. [15]).

Patch B is warped into the frame of patch A with the predicted flow (or the
predicted disparity, x_B = x_A - d) and compared with patch A on the pixels
whose sampling position falls inside the image.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _base_grid(b: int, h: int, w: int, device, dtype) -> Tensor:
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype), torch.arange(w, device=device, dtype=dtype), indexing="ij"
    )
    return torch.stack([xs, ys], dim=0)[None].expand(b, -1, -1, -1)


def warp_with_flow(img: Tensor, flow: Tensor) -> tuple[Tensor, Tensor]:
    """Sample ``img`` (B,C,H,W) at  p + flow(p).  Returns (warped, valid_mask (B,1,H,W))."""
    b, _, h, w = img.shape
    grid = _base_grid(b, h, w, img.device, flow.dtype) + flow
    x = grid[:, 0]
    y = grid[:, 1]
    valid = ((x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)).unsqueeze(1)
    xn = 2 * x / max(w - 1, 1) - 1
    yn = 2 * y / max(h - 1, 1) - 1
    sample_grid = torch.stack([xn, yn], dim=-1)
    warped = F.grid_sample(img, sample_grid.to(img.dtype), mode="bilinear", padding_mode="zeros", align_corners=True)
    return warped, valid


def warp_with_disparity(img: Tensor, disp: Tensor) -> tuple[Tensor, Tensor]:
    """Disparity convention x_B = x_A - d  ->  flow = (-d, 0)."""
    flow = torch.cat([-disp, torch.zeros_like(disp)], dim=1)
    return warp_with_flow(img, flow)


def ssim_dissimilarity(x: Tensor, y: Tensor, c1: float = 0.01**2, c2: float = 0.03**2) -> Tensor:
    """Per-pixel (1 - SSIM) / 2 with a 3x3 window (Monodepth formulation), values in [0, 1]."""
    mu_x = F.avg_pool2d(x, 3, 1, padding=1)
    mu_y = F.avg_pool2d(y, 3, 1, padding=1)
    sigma_x = F.avg_pool2d(x * x, 3, 1, padding=1) - mu_x**2
    sigma_y = F.avg_pool2d(y * y, 3, 1, padding=1) - mu_y**2
    sigma_xy = F.avg_pool2d(x * y, 3, 1, padding=1) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    ssim = num / den
    return torch.clamp((1 - ssim) / 2, 0, 1)


def photometric_loss(
    img_a: Tensor,
    img_b: Tensor,
    flow_ab: Tensor,
    alpha: float = 0.85,
    extra_mask: Tensor | None = None,
) -> Tensor:
    """alpha * SSIM-dissimilarity + (1 - alpha) * L1 between A and B warped to A."""
    warped, valid = warp_with_flow(img_b, flow_ab)
    if extra_mask is not None:
        valid = valid & extra_mask.bool()
    l1 = (img_a - warped).abs().mean(1, keepdim=True)
    dssim = ssim_dissimilarity(img_a, warped).mean(1, keepdim=True)
    per_pixel = alpha * dssim + (1 - alpha) * l1
    valid = valid.to(per_pixel.dtype)
    return (per_pixel * valid).sum() / valid.sum().clamp(min=1.0)
