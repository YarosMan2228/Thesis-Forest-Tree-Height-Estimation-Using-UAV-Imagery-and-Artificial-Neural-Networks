"""Classical dense-stereo baseline on the *same* patch pairs: OpenCV semi-global block matching (SGBM).

Same inputs (aligned patches, baseline along +x, pre-shifted B window), same Stage 3 (disparity -> metres,
z1 = 99th percentile in the crown box), but hand-crafted matching instead of the learned network.
This isolates the contribution of learning: any gap between SGBM and the network on identical data is due
to the matcher, not to the geometry or the labels (thesis 4.5 / chapter 7).
"""
from __future__ import annotations

import numpy as np
import torch


def sgbm_disparity(
    patch_a: np.ndarray,
    patch_b: np.ndarray,
    min_disp: int = -96,
    num_disp: int = 224,
    block: int = 5,
    uniqueness: int = 5,
    speckle_window: int = 50,
    lr_check: int = 2,
) -> np.ndarray:
    """Residual disparity (x_A - x_B, px) with OpenCV StereoSGBM; invalid pixels are NaN.

    patch_*: float32 (3,S,S) in [0,1].  With the pre-shifted B window the ground sits at about -offset px and
    crowns at positive residuals, hence the negative ``min_disp``.  ``uniqueness=0``, ``speckle_window=0`` and
    ``lr_check=-1`` switch the consistency filters off (more pixels, less reliable).
    """
    import cv2

    a = (np.transpose(patch_a, (1, 2, 0)) * 255).astype(np.uint8)
    b = (np.transpose(patch_b, (1, 2, 0)) * 255).astype(np.uint8)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    num_disp = int(np.ceil(num_disp / 16) * 16)
    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=block,
        P1=8 * block * block,
        P2=32 * block * block,
        uniquenessRatio=uniqueness,
        speckleWindowSize=speckle_window,
        speckleRange=2,
        disp12MaxDiff=lr_check,
        mode=cv2.STEREO_SGBM_MODE_HH,
    )
    d = sgbm.compute(ga, gb).astype(np.float32) / 16.0
    d[d < min_disp] = np.nan  # OpenCV marks invalid pixels with minDisparity - 1
    return d


def fill_invalid(disp: np.ndarray, fallback: float | None = None) -> np.ndarray:
    """Replace NaNs by the median of the valid pixels (or ``fallback``)."""
    out = disp.copy()
    valid = np.isfinite(out)
    if valid.sum() == 0:
        out[:] = 0.0 if fallback is None else fallback
        return out
    out[~valid] = np.median(out[valid]) if fallback is None else fallback
    return out


@torch.no_grad()
def classical_heights(dataset, geom_cfg, calib, limit: int = 0, min_disp: int = -96, num_disp: int = 224, block: int = 5, log=None, **sgbm_kw):
    """Run SGBM + Stage 3 over a :class:`PairDataset`; returns a DataFrame like ``evaluate_split``."""
    import time

    import pandas as pd

    from ..geometry import tree_height

    rows = []
    n = len(dataset) if not limit else min(limit, len(dataset))
    t0 = time.time()
    for i in range(n):
        s = dataset[i]
        pa, pb = s["patch_a"].numpy(), s["patch_b"].numpy()
        d = sgbm_disparity(pa, pb, min_disp=min_disp, num_disp=num_disp, block=block, **sgbm_kw)
        valid_frac = float(np.isfinite(d).mean())
        d = fill_invalid(d, fallback=-float(s["disp_offset_px"]))  # invalid -> ground level
        h, z1, z0 = tree_height(
            torch.from_numpy(d).view(1, 1, *d.shape),
            s["bbox_px"].view(1, 4),
            calib,
            z1_region=geom_cfg.z1_region,
            top_fraction=geom_cfg.top_fraction,
            top_percentile=geom_cfg.top_percentile,
            ring_px=geom_cfg.ring_px,
            z0_mode=getattr(geom_cfg, "z0_mode", "ring_median"),
            ring_percentile=getattr(geom_cfg, "ring_percentile", 10.0),
            altitude_m=s["altitude_m"].view(1),
            baseline_m=s["baseline_m"].view(1),
            gsd_m=s["gsd_m"].view(1),
            offset_px=s["disp_offset_px"].view(1),
        )
        rows.append(
            {
                "instance": s.get("instance", ""),
                "plot_id": s["plot_id"],
                "site": s["site"],
                "height_m": float(s["height_m"]),
                "height_pred_m": float(h),
                "z1": float(z1),
                "z0": float(z0),
                "valid_frac": valid_frac,
            }
        )
        if log and (i + 1) % 200 == 0:
            log(f"  {i + 1}/{n} ({(time.time() - t0) / (i + 1) * 1000:.0f} ms per tree)")
    df = pd.DataFrame(rows)
    df.attrs["seconds_per_tree"] = (time.time() - t0) / max(n, 1)
    return df
