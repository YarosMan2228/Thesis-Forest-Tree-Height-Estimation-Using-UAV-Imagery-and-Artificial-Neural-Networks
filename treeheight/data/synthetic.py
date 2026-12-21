"""Synthetic DTM-orthorectified forest scenes with exact height labels.

The renderer reproduces the imaging geometry of the NEON L1 camera product: a
flat terrain (the DTM) with crowns modelled as dome / cone height fields, seen
by a nadir camera at altitude H.  Each view is produced by *ray-casting every
ortho-grid cell back to the camera*, which is exactly what orthorectification
onto a DTM does, so crowns appear displaced away from the nadir by
r * h / (H - h), with occlusions, and the disparity between two views obeys the
``ortho_dtm`` model of :mod:`treeheight.geometry.calib`.

Used for unit tests, for checking that the pipeline can learn
(``treeheight synthetic`` + ``treeheight train``) and as a debugging tool - it
is not a substitute for NEON data.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, zoom
from tqdm import tqdm

from ..geometry import ScaleCalibration
from .dataset import INDEX_COLUMNS
from .instances import Instance, save_instance
from .patches import align_pair_to_baseline, rotate_pair_to_baseline
from .split import assign_splits


@dataclass
class SyntheticParams:
    scene_px: int = 768
    n_trees: tuple[int, int] = (8, 16)
    radius_px: tuple[int, int] = (14, 44)
    height_m: tuple[float, float] = (3.0, 35.0)
    patch_size: int = 256
    margin_px: int = 32
    nadir_a_jitter_px: float = 120.0     # view-A nadir offset from the scene centre
    ray_steps: int = 96
    noise_std: float = 0.015
    blur_sigma: float = 0.5
    random_baseline_axis: bool = True    # baseline along +-x or +-y (exercises the alignment code)
    # journal 211 (audit critic M7): an oblique baseline, as in the real L1 pairs (residual angle median 22 deg after
    # transpose/flip, journal 206).  None keeps the axis-aligned behaviour of every earlier synthetic result.
    baseline_angle_deg: float | None = None


def smooth_noise(rng: np.random.Generator, size: int, scales=(4, 16, 64), weights=(0.5, 0.3, 0.2)) -> np.ndarray:
    acc = np.zeros((size, size), dtype=np.float32)
    for s, w in zip(scales, weights):
        n = rng.random((size // s + 2, size // s + 2)).astype(np.float32)
        acc += w * zoom(n, s, order=1)[:size, :size]
    acc -= acc.min()
    acc /= max(float(acc.max()), 1e-6)
    return acc


def make_heightfield(rng: np.random.Generator, p: SyntheticParams):
    s = p.scene_px
    hf = np.zeros((s, s), dtype=np.float32)
    tid = np.full((s, s), -1, dtype=np.int32)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    n = int(rng.integers(p.n_trees[0], p.n_trees[1] + 1))
    trees = []
    for t in range(n):
        r = int(rng.integers(p.radius_px[0], p.radius_px[1] + 1))
        cx = float(rng.uniform(r + 48, s - r - 48))
        cy = float(rng.uniform(r + 48, s - r - 48))
        h = float(rng.uniform(*p.height_m))
        kind = str(rng.choice(["dome", "cone"]))
        d = np.hypot(xx - cx, yy - cy) / r
        prof = np.sqrt(np.clip(1 - d**2, 0, 1)) if kind == "dome" else np.clip(1 - d, 0, 1)
        z = (h * prof).astype(np.float32)
        upd = (d < 1) & (z > hf)
        hf[upd] = z[upd]
        tid[upd] = t
        color = np.array([rng.uniform(0.10, 0.30), rng.uniform(0.35, 0.60), rng.uniform(0.08, 0.25)], dtype=np.float32)
        trees.append({"id": t, "cx": cx, "cy": cy, "r": r, "h": h, "kind": kind, "color": color.tolist()})
    return hf, tid, trees


def make_textures(rng: np.random.Generator, hf: np.ndarray, tid: np.ndarray, trees: list[dict], p: SyntheticParams):
    s = p.scene_px
    g = smooth_noise(rng, s)
    fine = rng.random((s, s)).astype(np.float32)
    soil = np.array([0.42, 0.34, 0.22], dtype=np.float32)[:, None, None]
    grass = np.array([0.30, 0.46, 0.22], dtype=np.float32)[:, None, None]
    ground = soil * (1 - g[None]) + grass * g[None]
    ground *= 0.75 + 0.5 * fine[None]
    crown = np.zeros((3, s, s), dtype=np.float32)
    fine2 = smooth_noise(rng, s, scales=(2, 8), weights=(0.6, 0.4))
    for t in trees:
        m = tid == t["id"]
        if not m.any():
            continue
        col = np.array(t["color"], dtype=np.float32)[:, None]
        shade = 0.45 + 0.55 * (hf[m] / t["h"])
        crown[:, m] = col * shade * (0.7 + 0.6 * fine2[m])
    return np.clip(ground, 0, 1), np.clip(crown, 0, 1)


def render_view(hf, tid, ground, crown, nadir_px, calib: ScaleCalibration, p: SyntheticParams, rng: np.random.Generator):
    """Ray-cast the DTM-orthorectified image seen from a camera above ``nadir_px``."""
    s = hf.shape[0]
    H = calib.altitude_m
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    nx, ny = float(nadir_px[0]), float(nadir_px[1])
    hmax = float(hf.max()) + 1e-3
    ts = np.linspace(1.0 - hmax / H, 1.0, p.ray_steps, dtype=np.float32)
    hit_t = np.full((s, s), np.nan, dtype=np.float32)
    hit_x = xx.copy()
    hit_y = yy.copy()
    for t in ts:  # increasing t = ray descending; the first hit is the visible surface
        px = nx + t * (xx - nx)
        py = ny + t * (yy - ny)
        ray_h = H * (1.0 - t)
        ix = np.clip(np.rint(px).astype(np.int32), 0, s - 1)
        iy = np.clip(np.rint(py).astype(np.int32), 0, s - 1)
        inside = (px >= 0) & (px <= s - 1) & (py >= 0) & (py <= s - 1)
        surf = np.where(inside, hf[iy, ix], 0.0)
        new = np.isnan(hit_t) & (surf > 0) & (surf >= ray_h)
        hit_t[new] = t
        hit_x[new] = px[new]
        hit_y[new] = py[new]
    ix = np.clip(np.rint(hit_x).astype(np.int32), 0, s - 1)
    iy = np.clip(np.rint(hit_y).astype(np.int32), 0, s - 1)
    seen_id = np.where(np.isnan(hit_t), -1, tid[iy, ix]).astype(np.int32)
    seen_h = np.where(seen_id >= 0, hf[iy, ix], 0.0).astype(np.float32)
    rgb = np.where(seen_id[None] >= 0, crown[:, iy, ix], ground[:, iy, ix]).astype(np.float32)
    # per-view radiometry: gain, blur, sensor noise
    rgb *= float(rng.uniform(0.9, 1.1))
    if p.blur_sigma > 0:
        rgb = np.stack([gaussian_filter(c, p.blur_sigma) for c in rgb])
    rgb += rng.normal(0, p.noise_std, rgb.shape).astype(np.float32)
    return np.clip(rgb, 0, 1).astype(np.float32), seen_h, seen_id


def make_scene(rng: np.random.Generator, p: SyntheticParams, calib: ScaleCalibration) -> dict:
    hf, tid, trees = make_heightfield(rng, p)
    ground, crown = make_textures(rng, hf, tid, trees, p)
    s = p.scene_px
    c = s / 2.0
    nadir_a = (c + rng.uniform(-p.nadir_a_jitter_px, p.nadir_a_jitter_px), c + rng.uniform(-p.nadir_a_jitter_px, p.nadir_a_jitter_px))
    b_px = calib.baseline_m / calib.gsd_m
    if p.baseline_angle_deg is not None:
        th = np.radians(p.baseline_angle_deg)
        dx, dy = b_px * float(np.cos(th)), b_px * float(np.sin(th))   # image axes, y down
    else:
        axis = int(rng.integers(0, 4)) if p.random_baseline_axis else 0
        dx, dy = [(b_px, 0.0), (-b_px, 0.0), (0.0, b_px), (0.0, -b_px)][axis]
    nadir_b = (nadir_a[0] + dx, nadir_a[1] + dy)
    view_a, seen_h_a, seen_id_a = render_view(hf, tid, ground, crown, nadir_a, calib, p, rng)
    view_b, _, _ = render_view(hf, tid, ground, crown, nadir_b, calib, p, rng)
    return {
        "hf": hf,
        "tid": tid,
        "trees": trees,
        "view_a": view_a,
        "view_b": view_b,
        "seen_h_a": seen_h_a,
        "seen_id_a": seen_id_a,
        "nadir_a": nadir_a,
        "nadir_b": nadir_b,
    }


def extract_instances(
    scene: dict,
    p: SyntheticParams,
    calib: ScaleCalibration,
    plot_id: str,
    min_visible_px: int = 40,
    offset_height_m: float = 12.0,
    rotate_to_baseline: bool = False,
    view_b_maps: dict[str, np.ndarray] | None = None,
) -> list[Instance]:
    """``rotate_to_baseline`` mirrors ``data.rotate_to_baseline`` of the real build (journal 207/210/211): the window is read
    with the sqrt(2) margin and the pair is rotated so the baseline is exactly +x; otherwise transpose/flip only.
    ``view_b_maps`` (name -> (S, S) array in view-B coordinates, e.g. the exact height map of view B) are cut with the
    B window, aligned/rotated with the pair and returned in ``Instance.extra["maps"]`` - used by the geometry tests."""
    s = p.scene_px
    ps = p.patch_size
    ws = int(np.ceil(ps * np.sqrt(2) / 2.0)) * 2 if rotate_to_baseline else ps   # read size (build.py: size_read)
    out: list[Instance] = []
    gsd = calib.gsd_m
    # image y grows downwards, northing grows upwards
    bvec_px = (scene["nadir_b"][0] - scene["nadir_a"][0], scene["nadir_b"][1] - scene["nadir_a"][1])
    bvec_m = (bvec_px[0] * gsd, -bvec_px[1] * gsd)
    # crowns in B are displaced *against* the baseline direction; pre-shift the B window accordingly
    d0 = float(calib.height_to_disparity(offset_height_m)) if offset_height_m > 0 else 0.0
    norm = float(np.hypot(*bvec_px)) or 1.0
    u = (bvec_px[0] / norm, bvec_px[1] / norm)
    shift_b = (int(round(-u[0] * d0)), int(round(-u[1] * d0)))
    d0_eff = float(np.hypot(*shift_b))
    for t in scene["trees"]:
        m = scene["seen_id_a"] == t["id"]
        if int(m.sum()) < min_visible_px:
            continue
        ys, xs = np.nonzero(m)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        if (x1 - x0) > ps - 2 * p.margin_px or (y1 - y0) > ps - 2 * p.margin_px:
            continue
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        wx0, wy0 = cx - ws // 2, cy - ws // 2
        bx0, by0 = wx0 + shift_b[0], wy0 + shift_b[1]
        if min(wx0, wy0, bx0, by0) < 0 or max(wx0, bx0) + ws > s or max(wy0, by0) + ws > s:
            continue
        win = (slice(wy0, wy0 + ws), slice(wx0, wx0 + ws))
        win_b = (slice(by0, by0 + ws), slice(bx0, bx0 + ws))
        pa = np.ascontiguousarray(scene["view_a"][:, win[0], win[1]])
        pb = np.ascontiguousarray(scene["view_b"][:, win_b[0], win_b[1]])
        bbox = (float(x0 - wx0), float(y0 - wy0), float(x1 - wx0), float(y1 - wy0))
        label = float(np.percentile(scene["hf"][y0 : y1 + 1, x0 : x1 + 1], 99))
        masks = {"crown": m[win[0], win[1]].astype(np.uint8), "hmap": scene["seen_h_a"][win[0], win[1]].astype(np.float32)}
        for k, arr in (view_b_maps or {}).items():
            masks[f"{k}_b"] = np.ascontiguousarray(arr[win_b[0], win_b[1]]).astype(np.float32)
        # the image-space baseline (pixels, y down) drives the alignment; convert to a y-up metre vector afterwards
        if rotate_to_baseline:
            pa, pb, bbox, bvec_px_al, ops, masks = rotate_pair_to_baseline(pa, pb, bbox, bvec_px, ps, masks)
        else:
            pa, pb, bbox, bvec_px_al, ops, masks = align_pair_to_baseline(pa, pb, bbox, bvec_px, masks)
        bvec_m_al = (bvec_px_al[0] * gsd, -bvec_px_al[1] * gsd)
        out.append(
            Instance(
                patch_a=torch.from_numpy(pa),
                patch_b=torch.from_numpy(pb),
                height_m=label,
                plot_id=plot_id,
                centroid_utm=(cx * gsd, (s - cy) * gsd),
                altitude_m=calib.altitude_m,
                bbox_px=bbox,
                gsd_m=gsd,
                baseline_m=float(np.hypot(*bvec_m)),
                baseline_vec_m=bvec_m_al,
                disp_offset_px=d0_eff,
                site="SYNTH",
                year=0,
                score=1.0,
                epsg=0,
                source_a=f"{plot_id}/view_a",
                source_b=f"{plot_id}/view_b",
                orientation=ops,
                crown_mask=torch.from_numpy(masks["crown"].astype(bool)),
                height_map=torch.from_numpy(masks["hmap"]),
                extra={"kind": t["kind"], "apex_m": t["h"], "radius_px": t["r"],
                       **({"maps": {k: v for k, v in masks.items() if k not in ("crown", "hmap")}} if view_b_maps else {})},
            )
        )
    return out


def build_synthetic_dataset(
    root: str | Path,
    n_scenes: int = 40,
    seed: int = 0,
    params: SyntheticParams | None = None,
    calib: ScaleCalibration | None = None,
    split_fractions=(0.7, 0.15, 0.15),
    show_progress: bool = True,
    offset_height_m: float = 12.0,
    rotate_to_baseline: bool = False,
) -> pd.DataFrame:
    params = params or SyntheticParams()
    calib = calib or ScaleCalibration()
    root = Path(root)
    (root / "instances").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scenes = [f"scene_{i:04d}" for i in range(n_scenes)]
    splits = assign_splits(scenes, split_fractions, seed)
    rows = []
    for sid in tqdm(scenes, desc="synthetic scenes", disable=not show_progress):
        scene = make_scene(rng, params, calib)
        for k, inst in enumerate(extract_instances(scene, params, calib, sid, offset_height_m=offset_height_m, rotate_to_baseline=rotate_to_baseline)):
            rel = f"instances/{sid}/tree_{k:03d}.pt"
            save_instance(root / rel, inst)
            rows.append(
                {
                    "instance": rel,
                    "split": splits[sid],
                    "plot_id": sid,
                    "site": "SYNTH",
                    "year": 0,
                    "height_m": inst.height_m,
                    "altitude_m": inst.altitude_m,
                    "score": 1.0,
                    "baseline_m": inst.baseline_m,
                    "gsd_m": inst.gsd_m,
                }
            )
    index = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    index.to_csv(root / "index.csv", index=False)
    with open(root / "meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {"calib": calib.to_dict(), "params": asdict(params), "seed": seed, "n_scenes": n_scenes, "offset_height_m": offset_height_m,
             "rotate_to_baseline": rotate_to_baseline},
            f,
            indent=2,
        )
    return index
