"""Semi-synthetic stereo pairs with true height parallax from NEON true orthophotos and the lidar CHM (journals 389, 391).

The NEON L1 camera frames are orthorectified on a surface model that includes the canopy (journal 389): every crown sits
at its map position in every frame, so real pairs carry no height parallax.  This module re-renders what a frame
orthorectified on the bare-earth DTM would show - the geometry the ``ortho_dtm`` model of the thesis assumes: the ray of
every output pixel (camera above the nadir point n at height H above ground, ground point q) is marched down to its first
intersection with the canopy surface (CHM, bilinear) and the colour is taken from that camera's own L1 frame (a true
orthophoto) at the hit point.  The shift of a point h above ground between two rendered views is then exactly
d = B h / (gsd (H - h)) pixels, while textures, illumination and view-dependent reflectance stay real.  The same principle
drives the fully synthetic scenes of :mod:`treeheight.data.synthetic`.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def sample_map(img: torch.Tensor, origin_x: float, origin_y: float, res: float, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Bilinear sample of a north-up raster ``img`` (C, Hr, Wr) whose top-left corner is (origin_x, origin_y) and pixel size
    ``res``, at map points (xs, ys) of any identical shape -> (C, *xs.shape); outside the raster -> 0."""
    hr, wr = img.shape[-2:]
    xs, ys = xs.to(img.dtype), ys.to(img.dtype)
    gx = 2.0 * ((xs - origin_x) / res) / wr - 1.0
    gy = 2.0 * ((origin_y - ys) / res) / hr - 1.0
    shape = xs.shape
    grid = torch.stack([gx.reshape(1, 1, -1), gy.reshape(1, 1, -1)], dim=-1).to(img.dtype)
    out = F.grid_sample(img.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out[0, :, 0].reshape(img.shape[0], *shape)


def patch_grid(cx: float, cy: float, size: int, gsd: float, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Map coordinates of the pixel centres of a north-up ``size`` x ``size`` patch centred on (cx, cy)."""
    k = (torch.arange(size, dtype=torch.float64, device=device) - size / 2.0 + 0.5) * gsd
    ys, xs = torch.meshgrid(cy - k, cx + k, indexing="ij")
    return xs, ys


def render_view(texture: torch.Tensor, tex_origin: tuple[float, float], tex_res: float,
                chm: torch.Tensor, chm_origin: tuple[float, float], chm_res: float,
                nadir: tuple[float, float], altitude_m: float, qx: torch.Tensor, qy: torch.Tensor,
                z_step: float = 0.2) -> tuple[torch.Tensor, torch.Tensor]:
    """DTM-orthorectified view of the camera above ``nadir`` over the map grid (qx, qy).

    ``texture``: (3, h, w) true orthophoto of this camera in [0, 1]; ``chm``: (1, h, w) canopy height (m above ground,
    nodata as 0).  Returns ``rgb`` (3, S, S) and ``seen_h`` (S, S): the colour and the height of the surface point seen in
    each pixel.  Rays are marched from above the tallest canopy down to the ground in steps of ``z_step`` metres and the
    crossing is refined linearly between the last miss and the first hit."""
    dev = qx.device
    # local map coordinates (metres from the patch centre) keep float32 exact to well below a pixel; float64 on a
    # consumer GPU is ~30x slower
    x0, y0 = float(qx.mean()), float(qy.mean())
    dt = torch.float32
    qx = (qx - x0).to(dt)
    qy = (qy - y0).to(dt)
    nx, ny = float(nadir[0]) - x0, float(nadir[1]) - y0
    tex_origin = (tex_origin[0] - x0, tex_origin[1] - y0)
    chm_origin = (chm_origin[0] - x0, chm_origin[1] - y0)
    chm = chm.to(device=dev, dtype=dt)
    texture = texture.to(device=dev, dtype=dt)
    zmax = float(chm.max()) + 0.5
    zs = torch.arange(zmax, 0.0, -z_step, dtype=dt, device=dev)
    zs = torch.cat([zs, torch.zeros(1, dtype=dt, device=dev)])
    frac = (zs / altitude_m)[:, None, None]                       # fraction of the way from the ground up to the camera
    px = qx[None] + (nx - qx[None]) * frac
    py = qy[None] + (ny - qy[None]) * frac
    h = sample_map(chm, chm_origin[0], chm_origin[1], chm_res, px, py)[0]   # (K, S, S)
    f = h - zs[:, None, None]                                     # >= 0 where the ray is at or below the surface
    hit = f >= 0
    k = torch.argmax(hit.to(torch.int8), dim=0)                   # first hit from above (the last step, z = 0, always hits)
    kp = torch.clamp(k - 1, min=0)
    f1 = torch.gather(f, 0, k[None])[0]
    f0 = torch.gather(f, 0, kp[None])[0]
    z1 = zs[k]
    z0 = zs[kp]
    w = torch.where((k > 0) & (f0 < 0), f0 / (f0 - f1), torch.zeros_like(f0))
    zhit = z0 + w * (z1 - z0)
    xh = qx + (nx - qx) * zhit / altitude_m
    yh = qy + (ny - qy) * zhit / altitude_m
    rgb = sample_map(texture, tex_origin[0], tex_origin[1], tex_res, xh, yh)
    seen = sample_map(chm, chm_origin[0], chm_origin[1], chm_res, xh, yh)[0]
    return rgb.clamp(0, 1), seen


def read_texture_window(path: str, x0: float, y0: float, x1: float, y1: float) -> tuple[np.ndarray, tuple[float, float], float]:
    """RGB window [x0, x1] x [y0, y1] of a north-up frame at its native resolution -> ((3, h, w) float32 in [0, 1],
    top-left corner, pixel size); outside the frame -> 0."""
    from rasterio.windows import from_bounds

    from .patches import _open

    ds = _open(str(path))
    res = abs(ds.transform.a)
    win = from_bounds(x0, y0, x1, y1, ds.transform).round_offsets().round_lengths()
    arr = ds.read(indexes=[1, 2, 3], window=win, boundless=True, fill_value=0)
    ox = ds.transform.c + win.col_off * ds.transform.a
    oy = ds.transform.f + win.row_off * ds.transform.e
    arr = arr.astype(np.float32) / (255.0 if arr.dtype == np.uint8 else max(float(arr.max()), 1.0))
    return arr, (float(ox), float(oy)), float(res)


def read_chm_window(chm_index: pd.DataFrame, x0: float, y0: float, x1: float, y1: float, res: float = 1.0) -> tuple[np.ndarray, tuple[float, float], float]:
    """Canopy height over [x0, x1] x [y0, y1] pasted from all CHM tiles of ``chm_index`` (rows with path, left, right,
    bottom, top) on a ``res`` grid snapped to whole metres -> ((1, h, w) float32, top-left corner, res); nodata and
    negative values -> 0."""
    from rasterio.windows import from_bounds

    from .patches import _open

    gx0, gy1 = math.floor(x0 / res) * res, math.ceil(y1 / res) * res
    gx1, gy0 = math.ceil(x1 / res) * res, math.floor(y0 / res) * res
    w, h = int(round((gx1 - gx0) / res)), int(round((gy1 - gy0) / res))
    out = np.zeros((h, w), dtype=np.float32)
    hits = chm_index[(chm_index["left"] < gx1) & (chm_index["right"] > gx0) & (chm_index["bottom"] < gy1) & (chm_index["top"] > gy0)]
    for t in hits.itertuples():
        ds = _open(str(t.path))
        ax0, ax1 = max(gx0, t.left), min(gx1, t.right)
        ay0, ay1 = max(gy0, t.bottom), min(gy1, t.top)
        if ax1 <= ax0 or ay1 <= ay0:
            continue
        win = from_bounds(ax0, ay0, ax1, ay1, ds.transform).round_offsets().round_lengths()
        a = ds.read(1, window=win).astype(np.float32)
        if ds.nodata is not None:
            a[a == ds.nodata] = 0.0
        r0, c0 = int(round((gy1 - ay1) / res)), int(round((ax0 - gx0) / res))
        hh, ww = min(a.shape[0], h - r0), min(a.shape[1], w - c0)
        out[r0:r0 + hh, c0:c0 + ww] = a[:hh, :ww]
    out[~np.isfinite(out) | (out < 0)] = 0.0
    return out[None], (float(gx0), float(gy1)), float(res)


def crown_displacement(cx: float, cy: float, nadir: tuple[float, float], height_m: float, altitude_m: float) -> tuple[float, float]:
    """Where a DTM-orthorectified frame puts a point ``height_m`` above (cx, cy): displaced away from the nadir by
    r * h / (H - h)."""
    k = height_m / max(altitude_m - height_m, 1e-6)
    return k * (cx - nadir[0]), k * (cy - nadir[1])
