"""Patch extraction, quality filtering and baseline alignment (thesis 4.7.1, 5.4.3, 5.4.5)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

_RASTER_CACHE: dict[str, Any] = {}
_RASTER_CACHE_SIZE = 16


def _open(path: str):
    """Small LRU of open rasterio datasets (frames are re-read for many crowns)."""
    ds = _RASTER_CACHE.pop(path, None)
    if ds is None:
        import rasterio

        if len(_RASTER_CACHE) >= _RASTER_CACHE_SIZE:
            oldest = next(iter(_RASTER_CACHE))
            _RASTER_CACHE.pop(oldest).close()
        ds = rasterio.open(path)
    _RASTER_CACHE[path] = ds
    return ds


def close_raster_cache() -> None:
    for ds in _RASTER_CACHE.values():
        ds.close()
    _RASTER_CACHE.clear()


def read_patch(path: str | Path, cx: float, cy: float, size_px: int, fill: int = 0) -> NDArray[np.float32]:
    """Read a ``size_px`` square RGB window centred on UTM point (cx, cy) -> (3,S,S) float32 in [0,1]."""
    from rasterio.windows import Window

    ds = _open(str(path))
    row, col = ds.index(cx, cy)
    half = size_px // 2
    win = Window(col - half, row - half, size_px, size_px)
    arr = ds.read(indexes=[1, 2, 3], window=win, boundless=True, fill_value=fill)
    if arr.dtype != np.uint8:
        arr = np.clip(arr.astype(np.float32) / max(float(arr.max()), 1.0), 0, 1)
        return arr.astype(np.float32)
    return (arr.astype(np.float32) / 255.0).astype(np.float32)


def read_height_window(path: str | Path, cx: float, cy: float, size_px: int, gsd_out: float, nodata_fill: float = -1.0) -> NDArray[np.float32]:
    """Read a single-band raster (e.g. a 1 m canopy height model) around (cx, cy) and resample it to the
    ``size_px`` x ``size_px`` grid of a patch with pixel size ``gsd_out`` (nearest neighbour).
    Nodata / outside-raster pixels become ``nodata_fill``."""
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    ds = _open(str(path))
    half = size_px * gsd_out / 2.0
    win = from_bounds(cx - half, cy - half, cx + half, cy + half, ds.transform)
    arr = ds.read(1, window=win, out_shape=(size_px, size_px), resampling=Resampling.nearest, boundless=True, fill_value=ds.nodata if ds.nodata is not None else nodata_fill).astype(np.float32)
    if ds.nodata is not None:
        arr[arr == ds.nodata] = nodata_fill
    arr[~np.isfinite(arr)] = nodata_fill
    arr[arr < -1] = nodata_fill
    return arr


def bbox_utm_to_patch_px(
    bbox_utm: tuple[float, float, float, float], cx: float, cy: float, gsd: float, size_px: int
) -> tuple[float, float, float, float]:
    """UTM box (x0,y0,x1,y1) -> pixel box in a north-up patch centred on (cx, cy)."""
    x0u, y0u, x1u, y1u = bbox_utm
    half = size_px / 2.0
    px0 = (x0u - cx) / gsd + half
    px1 = (x1u - cx) / gsd + half
    py0 = (cy - y1u) / gsd + half  # top edge (max northing) -> smallest row
    py1 = (cy - y0u) / gsd + half
    return float(px0), float(py0), float(px1), float(py1)


def bad_pixel_fraction(patch: NDArray[np.float32]) -> float:
    """Fraction of pixels that are all-zero (no data / shadow) or all-saturated."""
    zero = np.all(patch <= 0.0, axis=0)
    sat = np.all(patch >= 0.999, axis=0)
    return float((zero | sat).mean())


def bbox_near_edge(bbox_px: tuple[float, float, float, float], size_px: int, margin_px: int) -> bool:
    x0, y0, x1, y1 = bbox_px
    return x0 < margin_px or y0 < margin_px or x1 > size_px - 1 - margin_px or y1 > size_px - 1 - margin_px


def rotate_pair_to_baseline(
    patch_a: NDArray[np.float32],
    patch_b: NDArray[np.float32],
    bbox_px: tuple[float, float, float, float],
    baseline_vec: tuple[float, float],
    size_out: int,
    masks: dict[str, np.ndarray] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], tuple[float, float, float, float], tuple[float, float], str, dict]:
    """Rotate both patches (read with a margin, ``size_in`` > ``size_out``) about their centre so that the baseline
    (nadir_B - nadir_A, image axes: y down) points exactly along +x, then centre-crop to ``size_out``.

    Why (journal 206): transpose/flip only maps the baseline to the nearest axis and leaves a residual angle of up to 45
    degrees (median 22 on the five-site build); the pre-shift of window B follows the full baseline vector, so a crown of
    height h keeps an unmatched shift of (d(h) - d0) * sin(theta) along y, which the 1-D correlation cannot see - measured as
    a -2 m bias of 20-30 m trees at theta > 20 deg.  Rotation removes it.  ``bbox_px`` (in the input patch) is rotated and
    replaced by the axis-aligned box of its rotated corners; masks (name -> (S,S)) are rotated with nearest neighbour.
    Returns (a, b, bbox, (|B|, 0), orientation "R<deg>", masks) - the same tuple as :func:`align_pair_to_baseline`.

    The crown box keeps its width and height and only its centre is rotated (audit critic 15.09, journal 210): the
    axis-aligned box of the rotated corners would grow by x1.63 in area for the median 20-degree angle and, since the box
    is the region over which z1 = P99 of the height map is taken, would pull the label of tall trees upward - the very
    effect the rotation is meant to isolate.
    """
    from scipy.ndimage import rotate as nd_rotate

    bx, by = float(baseline_vec[0]), float(baseline_vec[1])
    theta = float(np.degrees(np.arctan2(by, bx)))  # angle of the baseline in image axes (y down)
    size_in = patch_a.shape[-1]

    def rot(img: np.ndarray, order: int) -> np.ndarray:
        # scipy rotates counter-clockwise for positive angles in array (row, col) axes with y down -> clockwise on screen;
        # rotating by +theta maps the baseline direction (theta) onto +x
        axes = (-2, -1)
        return nd_rotate(img, theta, axes=axes, reshape=False, order=order, mode="constant", cval=0.0, prefilter=order > 1)

    a = rot(patch_a, 1).astype(np.float32)
    b = rot(patch_b, 1).astype(np.float32)
    masks = {k: rot(v, 0) for k, v in (masks or {}).items()}
    # bbox: rotate its CENTRE about the patch centre by -theta (image coordinates) and keep the original width/height
    c = (size_in - 1) / 2.0
    t = np.radians(-theta)
    x0, y0, x1, y1 = bbox_px
    w, h = x1 - x0, y1 - y0
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    cxr, cyr = (np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0]) - c) @ R.T + c
    off = (size_in - size_out) / 2.0
    lo = max(int(np.floor(off)), 0); hi = lo + size_out
    a, b = np.ascontiguousarray(a[:, lo:hi, lo:hi]), np.ascontiguousarray(b[:, lo:hi, lo:hi])
    masks = {k: np.ascontiguousarray(v[lo:hi, lo:hi]) for k, v in masks.items()}
    bbox = (float(cxr - w / 2.0 - lo), float(cyr - h / 2.0 - lo), float(cxr + w / 2.0 - lo), float(cyr + h / 2.0 - lo))
    bbox = tuple(float(np.clip(v, 0, size_out - 1)) for v in bbox)
    return a, b, bbox, (float(np.hypot(bx, by)), 0.0), f"R{theta:+.1f}", masks


def align_pair_to_baseline(
    patch_a: NDArray[np.float32],
    patch_b: NDArray[np.float32],
    bbox_px: tuple[float, float, float, float],
    baseline_vec: tuple[float, float],
    masks: dict[str, np.ndarray] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], tuple[float, float, float, float], tuple[float, float], str, dict]:
    """Transpose / horizontally flip both patches so that the baseline (nadir_B - nadir_A) points along +x.

    With the baseline along +x the disparity convention x_B = x_A - d gives d > 0 for points above
    the ground (see ``treeheight.geometry.calib``).  ``masks`` (name -> (S,S) array) are transformed alike.
    Returns (a, b, bbox, baseline_vec, orientation, masks).
    """
    a, b = patch_a, patch_b
    x0, y0, x1, y1 = bbox_px
    bx, by = float(baseline_vec[0]), float(baseline_vec[1])
    masks = dict(masks or {})
    ops = ""
    size = a.shape[-1]
    if abs(by) > abs(bx):  # transpose: new x = old y
        a = np.ascontiguousarray(np.transpose(a, (0, 2, 1)))
        b = np.ascontiguousarray(np.transpose(b, (0, 2, 1)))
        masks = {k: np.ascontiguousarray(v.T) for k, v in masks.items()}
        x0, y0, x1, y1 = y0, x0, y1, x1
        bx, by = by, bx
        ops += "T"
    if bx < 0:  # horizontal flip
        a = np.ascontiguousarray(a[:, :, ::-1])
        b = np.ascontiguousarray(b[:, :, ::-1])
        masks = {k: np.ascontiguousarray(v[:, ::-1]) for k, v in masks.items()}
        x0, x1 = (size - 1) - x1, (size - 1) - x0
        bx = -bx
        ops += "H"
    return a, b, (x0, y0, x1, y1), (bx, by), ops, masks
