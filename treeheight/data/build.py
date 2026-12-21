"""Build the paired-patch dataset from real frames + NEON crown labels (thesis 5.4).

Inputs
    * one or more NEON Tree Crowns CSV files (``<SITE>_<YEAR>.csv``),
    * one or more folders with georeferenced frames (NEON L1 camera frames
      ``DP1.30010.001`` - recommended - and/or L3 mosaic tiles).
Steps
    1. quality filters on the crown rows (score, height range)           5.4.5
    2. plot-level split by 1 km tile (geo_index)                           5.4.2
    3. for every crown: frame A = nadir closest to the crown, frame B =
       overlapping frame from another flight line (largest baseline)      5.4.3
    4. 256 px patches centred on the crown, edge / bad-pixel filters,
       alignment of the baseline to +x, ``.pt`` instance + index row       4.7.1 / 5.4.4
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import zlib

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .crowns import crown_centroids, filter_crowns, load_crowns_csv
from .dataset import INDEX_COLUMNS
from .frames import build_frame_index, default_group, frames_covering, select_pair, select_pairs_spread
from .instances import Instance, save_instance
from .patches import (
    rotate_pair_to_baseline,
    align_pair_to_baseline,
    bad_pixel_fraction,
    bbox_near_edge,
    bbox_utm_to_patch_px,
    close_raster_cache,
    read_height_window,
    read_patch,
)
from .split import assign_splits, check_no_leakage


def calib_offset_px(geom_cfg, altitude_m: float, baseline_m: float, gsd_m: float) -> float:
    """Disparity (px) of ``geom_cfg.offset_height_m`` for this pair - the patch-B window pre-shift."""
    from ..geometry import ScaleCalibration

    h0 = float(getattr(geom_cfg, "offset_height_m", 0.0) or 0.0)
    if h0 <= 0 or baseline_m <= 0:
        return 0.0
    calib = ScaleCalibration.from_config(geom_cfg)
    return float(calib.height_to_disparity(h0, altitude_m=altitude_m, baseline_m=baseline_m, gsd_m=gsd_m))


@dataclass
class BuildStats:
    total: int = 0
    no_frames: int = 0
    no_pair: int = 0
    edge: int = 0
    bad_pixels: int = 0
    saved: int = 0
    altitude_by_frame: int = 0  # instances whose H is the mean of the two frames' heights (brief 25.09, B.1)
    altitude_fallback: int = 0  # altitude_by_frame given, but a frame of the pair is missing from it -> site value
    too_tall: int = 0  # virtual flight: tree above max_rel_height * H, or canopy in the window too close to the camera
    out_of_window: int = 0  # virtual flight: crown top would leave the pre-shifted patch B (|d - d0| > max_net_px) or photograph B

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def random_rotation_vector(site: str, cx: float, cy: float, baseline: float) -> tuple[tuple[float, float], float]:
    """Control build (journal 232): a pseudo-random direction of length ``baseline``, deterministic per crown (crc32 of
    site/centroid, stable across processes and machines), used instead of the baseline direction by rotate_pair_to_baseline."""
    rng = np.random.default_rng(zlib.crc32(f"{site}:{cx:.2f}:{cy:.2f}".encode()))
    th = float(rng.uniform(0.0, 2.0 * np.pi))
    return (baseline * float(np.cos(th)), baseline * float(np.sin(th))), float(np.degrees(th))


# Virtual low-altitude flight (journal 682): the geometry of the own drone flights (docs/uav_field_protocol.md: nadir
# series at 35-50 m, pair steps 1 and 2 of photographs taken 4-12 m apart) applied to the NEON textures and CHM.
# Where the crown top lies in photograph A follows the labels of the own flights (journal 683).
VIRTUAL_FLIGHT_DEFAULT = {
    "altitude_m": (35.0, 55.0),     # flight height above ground, uniform
    "step_m": (4.0, 12.0),          # distance between consecutive photographs, uniform; pair j uses (j + 1) steps
    "across_tan": 0.95,             # crown top in photograph A: off-nadir tangent across the track, uniform in +-this
    "along_tan": 0.2,               # ... and along the track (the label is taken from the photograph closest to it)
    "frame_along_tan": 0.75,        # photograph B must still see the top: |along-track tangent in B| above this -> skipped
    "same_texture_prob": 0.5,       # both views textured from frame A (same illumination, as two photographs seconds apart)
    "max_rel_height": 0.7,          # trees above this share of the flight height are skipped
    "max_net_px": 112.0,            # |disparity of the top - pre-shift| above this: the top leaves patch B (128 - 16 px)
}


def virtual_flight(site: str, cx: float, cy: float, pair_rank: int, vf: dict, height_m: float = 0.0) -> dict:
    """Camera positions of a virtual drone pair for one crown, deterministic per crown (crc32 of site/centroid): flight
    height, flight direction along one of the four map axes, nadir of photograph A and the nadir of photograph B
    ``pair_rank + 1`` steps further.  The position of the crown top in photograph A is drawn as an off-nadir tangent
    (across and along the track), so the nadir lies ``tangent * (H - height_m)`` from the crown; on the own flights the
    tops lie up to a tangent of 0.97 across and mostly below 0.2 along the track (journal 683).  All pairs of a crown
    share the flight, as the steps of one series.  ``top_along_tan_b`` is the along-track tangent of the top in B."""
    rng = np.random.default_rng(zlib.crc32(f"vf:{site}:{cx:.2f}:{cy:.2f}".encode()))
    altitude = float(rng.uniform(*vf["altitude_m"]))
    step = float(rng.uniform(*vf["step_m"]))
    th = float(rng.integers(0, 4)) * np.pi / 2.0
    t_across = float(rng.uniform(-1.0, 1.0)) * float(vf["across_tan"])
    t_along = float(rng.uniform(-1.0, 1.0)) * float(vf["along_tan"])
    same = bool(rng.uniform() < float(vf["same_texture_prob"]))
    ux, uy = float(np.cos(th)), float(np.sin(th))            # flight direction; (-uy, ux) is across the track
    clear = max(altitude - float(height_m), 1e-6)            # camera height above the crown top
    na = (cx - (t_along * ux - t_across * uy) * clear, cy - (t_along * uy + t_across * ux) * clear)
    b = (pair_rank + 1) * step
    nb = (na[0] + b * ux, na[1] + b * uy)
    return {"altitude_m": altitude, "nadir_a": na, "nadir_b": nb, "baseline_m": b, "same_texture": same, "steps": pair_rank + 1,
            "top_tan_a": (t_across, t_along), "top_along_tan_b": t_along - b / clear}


def make_instance(
    fa: pd.Series,
    fb: pd.Series,
    r,
    tile: str,
    data_cfg,
    geom_cfg,
    gsd: float,
    size: int,
    altitude: float,
    chm: pd.DataFrame | None = None,
) -> tuple[Instance | None, str]:
    """One paired-patch instance for crown row ``r`` (itertuple with x0, y0, x1, y1, cx, cy, height_m, site, year,
    score, tile, area_m2) from frames ``fa`` / ``fb`` (rows of the frame index).  Returns ``(instance, "")`` or
    ``(None, reason)`` with reason in {"edge", "bad_pixels"}; the same code path serves the dataset build and the
    test-time evaluation over several pairs of the same tree."""
    bbox = bbox_utm_to_patch_px((r.x0, r.y0, r.x1, r.y1), r.cx, r.cy, gsd, size)
    if bbox_near_edge(bbox, size, data_cfg.edge_margin_px):
        return None, "edge"
    bvec = (float(fb["nadir_x"] - fa["nadir_x"]), float(fb["nadir_y"] - fa["nadir_y"]))
    baseline = float(np.hypot(*bvec))
    # crowns in frame B are displaced towards frame A's nadir: pre-shift the B window by the
    # disparity of a typical crown so that tall trees stay inside the patch (thesis 4.7.1 caveat)
    d0 = calib_offset_px(geom_cfg, altitude, baseline, gsd)
    shift_m = d0 * gsd
    cx_b = r.cx - bvec[0] / baseline * shift_m
    cy_b = r.cy - bvec[1] / baseline * shift_m
    rotate = bool(getattr(data_cfg, "rotate_to_baseline", False))
    # rotation needs a margin of sqrt(2) so the centre crop after rotation has no empty corners (journal 207)
    size_read = int(np.ceil(size * np.sqrt(2) / 2.0)) * 2 if rotate else size
    if rotate:
        bbox = bbox_utm_to_patch_px((r.x0, r.y0, r.x1, r.y1), r.cx, r.cy, gsd, size_read)
    pa = read_patch(fa["path"], r.cx, r.cy, size_read)
    pb = read_patch(fb["path"], cx_b, cy_b, size_read)
    # the bad-pixel filter is applied to the FINAL size x size patches: with rotation the read window is 2x larger in area
    # and would reject a different set of trees (audit critic 15.09, journal 210), making before/after incomparable
    if not rotate and (bad_pixel_fraction(pa) > data_cfg.max_bad_pixel_frac or bad_pixel_fraction(pb) > data_cfg.max_bad_pixel_frac):
        return None, "bad_pixels"
    masks = {}
    if chm is not None:
        tile_chm = chm[(chm["left"] <= r.cx) & (chm["right"] > r.cx) & (chm["bottom"] <= r.cy) & (chm["top"] > r.cy)]
        if len(tile_chm):
            masks["height_map"] = read_height_window(tile_chm.iloc[0]["path"], r.cx, r.cy, size_read, gsd)
    ops = ""
    rot_random_deg = None
    if rotate:
        # image y grows downward: work in image axes (flip the y component); after rotation the baseline is exactly +x
        rot_vec = (bvec[0], -bvec[1])
        if bool(getattr(data_cfg, "rotate_random_angle", False)):
            # control build (journal 232): a random direction, deterministic per crown, replaces the baseline direction so the
            # patch gets the same rotation/resampling but no orientation normalisation; stereo geometry is NOT preserved
            rot_vec, rot_random_deg = random_rotation_vector(str(r.site), float(r.cx), float(r.cy), baseline)
        pa, pb, bbox, bvec_img, ops, masks = rotate_pair_to_baseline(pa, pb, bbox, rot_vec, size, masks)
        bvec = (bvec_img[0], 0.0)
        if bad_pixel_fraction(pa) > data_cfg.max_bad_pixel_frac or bad_pixel_fraction(pb) > data_cfg.max_bad_pixel_frac:
            return None, "bad_pixels"
    elif data_cfg.align_baseline_to_x:
        # image y grows downward: the alignment works in image axes, so flip the y component
        pa, pb, bbox, bvec_img, ops, masks = align_pair_to_baseline(pa, pb, bbox, (bvec[0], -bvec[1]), masks)
        bvec = (bvec_img[0], -bvec_img[1])
    inst = Instance(
        patch_a=torch.from_numpy(pa),
        patch_b=torch.from_numpy(pb),
        height_m=float(r.height_m),
        plot_id=str(tile),
        centroid_utm=(float(r.cx), float(r.cy)),
        altitude_m=altitude,
        bbox_px=bbox,
        gsd_m=gsd,
        baseline_m=baseline,
        baseline_vec_m=bvec,
        disp_offset_px=d0,
        site=str(r.site),
        year=int(r.year),
        score=float(r.score),
        epsg=int(fa["epsg"]),
        source_a=str(fa["name"]),
        source_b=str(fb["name"]),
        orientation=ops,
        height_map=torch.from_numpy(np.ascontiguousarray(masks["height_map"])) if "height_map" in masks else None,
        extra={"tile": str(r.tile), "area_m2": float(r.area_m2), **({"rot_random_deg": rot_random_deg} if rot_random_deg is not None else {})},
    )
    return inst, ""


def make_instance_rendered(
    fa: pd.Series,
    fb: pd.Series,
    r,
    tile: str,
    data_cfg,
    geom_cfg,
    gsd: float,
    size: int,
    altitude_a: float,
    altitude_b: float,
    chm: pd.DataFrame,
    device: str = "cpu",
    z_step: float = 0.2,
    bbox_scale: float = 1.0,
) -> tuple[Instance | None, str]:
    """Like :func:`make_instance`, but both patches are re-rendered as DTM-orthorectified views of the two cameras
    (:mod:`treeheight.data.render`; journals 389, 391): real textures from each camera's own L1 frame, true height
    parallax from the lidar CHM.  Patch A is centred on the crown top as frame A would show it, patch B is pre-shifted
    as in :func:`make_instance`, the dense reference is the height of the surface seen in each pixel of view A, and the
    instance height H is the mean of the two cameras' heights (each view is rendered with its own).  ``bbox_scale``
    enlarges the crown box around its centre: from a low camera the crown looks H / (H - h) times larger than its
    footprint (virtual flights, journal 683); 1.0 for the real NEON heights, where this factor is 1.01-1.03."""
    from .render import crown_displacement, patch_grid, read_chm_window, read_texture_window, render_view

    na = (float(fa["nadir_x"]), float(fa["nadir_y"]))
    nb = (float(fb["nadir_x"]), float(fb["nadir_y"]))
    bvec = (nb[0] - na[0], nb[1] - na[1])
    baseline = float(np.hypot(*bvec))
    altitude = 0.5 * (float(altitude_a) + float(altitude_b))
    dxa, dya = crown_displacement(float(r.cx), float(r.cy), na, float(r.height_m), float(altitude_a))
    cxa, cya = float(r.cx) + dxa, float(r.cy) + dya
    bbox = bbox_utm_to_patch_px((r.x0 + dxa, r.y0 + dya, r.x1 + dxa, r.y1 + dya), cxa, cya, gsd, size)
    if bbox_scale != 1.0:
        bx, by = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
        bw, bh = 0.5 * bbox_scale * (bbox[2] - bbox[0]), 0.5 * bbox_scale * (bbox[3] - bbox[1])
        bbox = (bx - bw, by - bh, bx + bw, by + bh)
    if bbox_near_edge(bbox, size, data_cfg.edge_margin_px):
        return None, "edge"
    d0 = calib_offset_px(geom_cfg, altitude, baseline, gsd)
    cxb = cxa - bvec[0] / baseline * d0 * gsd
    cyb = cya - bvec[1] / baseline * d0 * gsd
    half = size * gsd / 2.0 + 1.0
    # canopy heights first (cheap, 1 m): they bound how far towards the nadir a ray travels before reaching the ground
    z_cap = 70.0
    reach = [((n[0] - c[0]) * z_cap / h, (n[1] - c[1]) * z_cap / h)
             for n, c, h in ((na, (cxa, cya), altitude_a), (nb, (cxb, cyb), altitude_b))]
    xs = [cxa - half, cxa + half, cxb - half, cxb + half, cxa + reach[0][0], cxb + reach[1][0]]
    ys = [cya - half, cya + half, cyb - half, cyb + half, cya + reach[0][1], cyb + reach[1][1]]
    cw, co, cres = read_chm_window(chm, min(xs) - half, min(ys) - half, max(xs) + half, max(ys) + half)
    zmax = float(cw.max()) + 0.5
    if zmax > min(float(altitude_a), float(altitude_b)) - 2.0:  # the rays start below the camera (low virtual flights)
        return None, "too_tall"

    def view(frame, n, h_cam, cx, cy):
        rx, ry = (n[0] - cx) * zmax / h_cam, (n[1] - cy) * zmax / h_cam
        x0, x1 = min(cx - half, cx - half + rx), max(cx + half, cx + half + rx)
        y0, y1 = min(cy - half, cy - half + ry), max(cy + half, cy + half + ry)
        tex, to, tres = read_texture_window(frame["path"], x0, y0, x1, y1)
        qx, qy = patch_grid(cx, cy, size, gsd, device)
        return render_view(torch.from_numpy(tex).to(device), to, tres, torch.from_numpy(cw).to(device), co, cres,
                           n, float(h_cam), qx, qy, z_step)

    ra, seen_a = view(fa, na, altitude_a, cxa, cya)
    rb, _ = view(fb, nb, altitude_b, cxb, cyb)
    pa = np.ascontiguousarray(ra.cpu().numpy(), dtype=np.float32)
    pb = np.ascontiguousarray(rb.cpu().numpy(), dtype=np.float32)
    if bad_pixel_fraction(pa) > data_cfg.max_bad_pixel_frac or bad_pixel_fraction(pb) > data_cfg.max_bad_pixel_frac:
        return None, "bad_pixels"
    masks = {"height_map": seen_a.cpu().numpy().astype(np.float32)}
    ops = ""
    if data_cfg.align_baseline_to_x:
        pa, pb, bbox, bvec_img, ops, masks = align_pair_to_baseline(pa, pb, bbox, (bvec[0], -bvec[1]), masks)
        bvec = (bvec_img[0], -bvec_img[1])
    inst = Instance(
        patch_a=torch.from_numpy(np.ascontiguousarray(pa)),
        patch_b=torch.from_numpy(np.ascontiguousarray(pb)),
        height_m=float(r.height_m),
        plot_id=str(tile),
        centroid_utm=(float(r.cx), float(r.cy)),
        altitude_m=altitude,
        bbox_px=bbox,
        gsd_m=gsd,
        baseline_m=baseline,
        baseline_vec_m=bvec,
        disp_offset_px=d0,
        site=str(r.site),
        year=int(r.year),
        score=float(r.score),
        epsg=int(fa["epsg"]),
        source_a=str(fa["name"]),
        source_b=str(fb["name"]),
        orientation=ops,
        height_map=torch.from_numpy(np.ascontiguousarray(masks["height_map"])),
        extra={"tile": str(r.tile), "area_m2": float(r.area_m2), "rendered": True, "altitude_a_m": float(altitude_a),
               "altitude_b_m": float(altitude_b), "crown_shift_a_m": (float(dxa), float(dya))},
    )
    return inst, ""


def index_row(rel: str, split: str, tile: str, r, altitude: float, baseline: float, gsd: float, tree_id: str = "", pair_rank: int = 0) -> dict:
    return {
        "instance": rel,
        "split": split,
        "plot_id": str(tile),
        "site": str(r.site),
        "year": int(r.year),
        "height_m": float(r.height_m),
        "altitude_m": altitude,
        "score": float(r.score),
        "baseline_m": baseline,
        "gsd_m": gsd,
        "tree_id": tree_id,
        "pair_rank": int(pair_rank),
    }


def build_dataset(
    crown_csvs: Iterable[str | Path],
    frame_sources: Iterable[str | Path],
    out_root: str | Path,
    data_cfg,
    geom_cfg,
    *,
    altitude_by_site: dict[str, float] | None = None,
    altitude_by_frame: dict[str, float] | None = None,
    render: bool = False,
    render_device: str = "cpu",
    virtual_flight_cfg: dict | None = None,
    limit_per_tile: int = 0,
    max_instances: int = 0,
    seed: int = 0,
    group_fn: Callable[[str], str] | None = None,
    force_test_plots: Iterable[str] = (),
    show_progress: bool = True,
    nadir_csv: str | Path | None = None,
    split_manifest: str | Path | None = None,
    geo_indices=None,
    chm_sources: Iterable[str | Path] | None = None,
) -> pd.DataFrame:
    """``split_manifest`` (CSV with site, geo_index, split from ``treeheight label-stats``) fixes the tile split;
    ``geo_indices`` restricts the crown rows to those tiles (memory-friendly for the 1-2 GB site CSVs);
    ``chm_sources`` (folders with the lidar CHM tiles) adds a per-pixel reference height map to every instance
    for dense supervision (``loss.lambda_dense``); ``altitude_by_frame`` (frame file name -> flight height above
    ground, m) sets the height of each instance to the mean of its two frames (brief 25.09, B.1: per-frame H
    instead of one value per site); pairs with a frame missing from it fall back to ``altitude_by_site``.
    ``render`` re-renders both patches as DTM-orthorectified views with true height parallax from the lidar CHM
    (:func:`make_instance_rendered`, journals 389, 391; needs ``chm_sources``; each view uses its own frame's height
    from ``altitude_by_frame``).  ``virtual_flight_cfg`` (with ``render``; see :data:`VIRTUAL_FLIGHT_DEFAULT`) replaces the
    camera positions and flight heights of the real frames by those of a low virtual drone flight (:func:`virtual_flight`,
    journal 682); the real frames only supply the textures.  A ``run_meta.json`` (commit, host, index hash) is written
    next to the index."""
    out_root = Path(out_root)
    if virtual_flight_cfg is not None:
        if not render:
            raise ValueError("virtual_flight_cfg needs render=True")
        virtual_flight_cfg = {**VIRTUAL_FLIGHT_DEFAULT, **virtual_flight_cfg}
    if render and (chm_sources is None or bool(getattr(data_cfg, "rotate_to_baseline", False))):
        raise ValueError("render mode needs chm_sources and the transpose/flip alignment (not rotate_to_baseline)")
    (out_root / "instances").mkdir(parents=True, exist_ok=True)

    frames = build_frame_index(frame_sources, group_fn or default_group, nadir_csv=nadir_csv)
    chm = build_frame_index(chm_sources, lambda name: "chm") if chm_sources else None
    gsd = float(frames["gsd"].median())
    size = int(data_cfg.patch_size)
    half_m = size / 2.0 * gsd

    dfs = []
    filter_stats = {}
    for csv in crown_csvs:
        df = load_crowns_csv(csv, geo_indices=geo_indices)
        df, st = filter_crowns(df, data_cfg.min_score, data_cfg.min_height_m, data_cfg.max_height_m)
        filter_stats[str(csv)] = st
        dfs.append(df)
    crowns = crown_centroids(pd.concat(dfs, ignore_index=True))

    # cheap pre-filter: crowns inside the union of frame footprints
    inside = np.zeros(len(crowns), dtype=bool)
    for fr in frames.itertuples():
        inside |= (
            (crowns["cx"] >= fr.left) & (crowns["cx"] <= fr.right) & (crowns["cy"] >= fr.bottom) & (crowns["cy"] <= fr.top)
        ).to_numpy()
    crowns = crowns[inside].reset_index(drop=True)

    splits = assign_splits(crowns["geo_index"].unique(), data_cfg.split_fractions, data_cfg.split_seed, force_test_plots)
    if split_manifest is not None:  # fixed plot-level split shared by all experiments (thesis 5.4.2)
        man = pd.read_csv(split_manifest)
        fixed = {str(r.geo_index): str(r.split) for r in man.itertuples()}
        splits.update({k: fixed[k] for k in splits if k in fixed})
    stats = BuildStats()
    rows = []
    rng = np.random.default_rng(seed)
    done = False
    tiles = list(crowns.groupby("geo_index"))
    for tile, group in tqdm(tiles, desc="tiles", disable=not show_progress):
        if limit_per_tile and len(group) > limit_per_tile:
            group = group.sample(limit_per_tile, random_state=int(rng.integers(0, 2**31 - 1)))
        for k, r in enumerate(group.itertuples()):
            stats.total += 1
            covering = frames_covering(frames, r.x0, r.y0, r.x1, r.y1, margin_m=half_m)
            if len(covering) == 0:
                stats.no_frames += 1
                continue
            target = getattr(data_cfg, "target_baseline_m", 0.0) or None
            n_pairs = int(getattr(data_cfg, "pairs_per_tree", 1) or 1)
            if n_pairs > 1:
                lo, hi = getattr(data_cfg, "baseline_range_m", (0.0, 0.0))
                pairs = select_pairs_spread(covering, r.cx, r.cy, data_cfg.pair_strategy, k=n_pairs, lo=lo, hi=hi, target_baseline_m=target)
            else:
                one = select_pair(covering, r.cx, r.cy, data_cfg.pair_strategy, target_baseline_m=target)
                pairs = [one] if one is not None else []
            if not pairs:
                stats.no_pair += 1
                continue
            site_altitude = float((altitude_by_site or {}).get(str(r.site), geom_cfg.altitude_m))
            tree_id = f"{tile}/{k:06d}"
            for j, (fa, fb) in enumerate(pairs):  # pandas rows: use item access (``.name`` is the row index)
                altitude = site_altitude
                if altitude_by_frame is not None:
                    ha, hb = altitude_by_frame.get(str(fa["name"])), altitude_by_frame.get(str(fb["name"]))
                    if ha is not None and hb is not None and np.isfinite(ha) and np.isfinite(hb):
                        altitude = 0.5 * (float(ha) + float(hb))
                        stats.altitude_by_frame += 1
                    else:
                        stats.altitude_fallback += 1
                vf = None
                if virtual_flight_cfg is not None:  # low virtual flight: own camera positions, real frames as textures
                    vf = virtual_flight(str(r.site), float(r.cx), float(r.cy), j, virtual_flight_cfg, float(r.height_m))
                    altitude = vf["altitude_m"]
                    if float(r.height_m) > float(virtual_flight_cfg["max_rel_height"]) * altitude:
                        stats.too_tall += 1
                        continue
                    net = (vf["baseline_m"] * float(r.height_m) / (gsd * (altitude - float(r.height_m)))
                           - calib_offset_px(geom_cfg, altitude, vf["baseline_m"], gsd))
                    if abs(net) > float(virtual_flight_cfg["max_net_px"]) or abs(vf["top_along_tan_b"]) > float(virtual_flight_cfg["frame_along_tan"]):
                        stats.out_of_window += 1
                        continue
                    fa, fb = fa.copy(), (fa if vf["same_texture"] else fb).copy()
                    fa["nadir_x"], fa["nadir_y"] = vf["nadir_a"]
                    fb["nadir_x"], fb["nadir_y"] = vf["nadir_b"]
                rel = f"instances/{r.site}_{r.year}/{tile}/{k:06d}.pt" if j == 0 else f"instances/{r.site}_{r.year}/{tile}/{k:06d}_p{j}.pt"
                if (out_root / rel).exists():  # resume: the instance was written by an earlier run
                    stored_alt = float(torch.load(out_root / rel, map_location="cpu", weights_only=True).get("altitude_m", altitude))
                    if abs(stored_alt - altitude) < 0.5:  # same geometry -> reuse; otherwise rebuild (journal 85)
                        baseline = float(np.hypot(fb["nadir_x"] - fa["nadir_x"], fb["nadir_y"] - fa["nadir_y"]))
                        stats.saved += 1
                        rows.append(index_row(rel, splits[str(tile)], tile, r, altitude, baseline, gsd, tree_id, j))
                        continue
                if render:
                    h_a = altitude if vf is not None else (altitude_by_frame or {}).get(str(fa["name"]), altitude)
                    h_b = altitude if vf is not None else (altitude_by_frame or {}).get(str(fb["name"]), altitude)
                    inst, reason = make_instance_rendered(fa, fb, r, tile, data_cfg, geom_cfg, gsd, size, h_a, h_b, chm,
                                                          device=render_device,
                                                          bbox_scale=altitude / (altitude - float(r.height_m)) if vf is not None else 1.0)
                else:
                    inst, reason = make_instance(fa, fb, r, tile, data_cfg, geom_cfg, gsd, size, altitude, chm)
                if inst is None:
                    if reason == "edge":
                        stats.edge += 1
                    elif reason == "too_tall":
                        stats.too_tall += 1
                    else:
                        stats.bad_pixels += 1
                    continue
                if vf is not None:
                    inst.extra.update(virtual_flight=True, steps=int(vf["steps"]), same_texture=bool(vf["same_texture"]),
                                      nadir_a_offset_m=(float(vf["nadir_a"][0] - r.cx), float(vf["nadir_a"][1] - r.cy)),
                                      top_tan_a=tuple(float(v) for v in vf["top_tan_a"]))
                save_instance(out_root / rel, inst)
                rows.append(index_row(rel, splits[str(tile)], tile, r, altitude, inst.baseline_m, gsd, tree_id, j))
                stats.saved += 1
                if max_instances and stats.saved >= max_instances:
                    done = True
                    break
            if done:
                break
        # partial index after every tile, so an interrupted build still leaves a usable dataset
        pd.DataFrame(rows, columns=INDEX_COLUMNS).to_csv(out_root / "index.partial.csv", index=False)
        if done:
            break
    close_raster_cache()

    index = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    if len(index):
        check_no_leakage(index)
    index.to_csv(out_root / "index.csv", index=False)
    with open(out_root / "build_stats.json", "w", encoding="utf-8") as f:
        json.dump({"stats": stats.as_dict(), "filters": filter_stats, "gsd_m": gsd, "n_frames": int(len(frames))}, f, indent=2)
    from ..utils.provenance import write_run_meta  # brief 25.09: every run writes run_meta.json

    write_run_meta(out_root, extra={"kind": "build_dataset", "data_root": str(out_root), "index_csv": str(out_root / "index.csv"),
                                    "altitude_by_site": altitude_by_site,
                                    "altitude_by_frame_n": None if altitude_by_frame is None else len(altitude_by_frame),
                                    "render": bool(render),
                                    "virtual_flight": virtual_flight_cfg,
                                    "crown_csvs": [str(c) for c in crown_csvs] if isinstance(crown_csvs, (list, tuple)) else None})
    return index
