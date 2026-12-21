"""Rendered pairs over Latvian forest from LĢIA open data (journal 482): a check of the frozen T2 and of the other models on
Latvian trees, built as T2's own training pairs (journals 389, 391) and the Krkonoše check (journal 479).

For every tile chosen by ``lgia_select.py``:
- a 1 m canopy height model from the tile's airborne lidar points (DSM = highest return, DTM = ground class 2,
  ``treeheight.data.lgia``);
- tree tops are the local maxima of the CHM smoothed with a Gaussian of 1 m, each the highest point within a circle whose
  diameter is the crown box side of a NEON tree of its height, at least 3 m; a top in a cell with a building point
  (class 6) is dropped.  DeepForest, planned in journal 482, was dropped before any model saw the data (journal 485):
  on the 0.25 m orthophoto only 7 of its 29 660 boxes in the first tile reached the NEON confidence of 0.5, and its
  boxes split the crowns;
- the box of a top is a square with the median side of the NEON crown boxes of that height on the five training sites,
  s = 1.02 + 0.164 h m (DeepForest boxes with confidence >= 0.5, 3-60 m; journal 485);
- the label of a crown is the 99th percentile of the CHM cells whose centres lie in its box (the NEON label rule,
  section 3.4), kept between 3 and 60 m;
- 120 crowns drawn at random (seed 0) among those at least 60 m from the tile edge, two pairs each with the virtual
  cameras of the Krkonoše check (H = 1000 m, baselines 300 and 400 m); the texture is the 0.25 m orthophoto, sampled
  bilinearly by the renderer.

    .venv/Scripts/python scripts/latvia_like/lgia_render.py --selection data/latvia_like/lgia/selection_0929/selection.csv \
        --raw data/latvia_like/lgia/raw --out data/latvia_like/lgia_render
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from krkonose_render import H_CAM, PAIRS  # noqa: E402  - the same virtual cameras as the Krkonoše check

EPSG = 3059  # LKS-92 / Latvia TM
N_PER_TILE = 120
EDGE_M = 60.0
MIN_H, MAX_H = 3.0, 60.0
SEED = 0
SMOOTH_SIGMA_M = 1.0
BOX_A, BOX_B = 1.02, 0.164  # NEON crown box side (m) = A + B h on the five training sites (journal 485)
BUILDING_CLASS = 6


def p99_in_box(chm: np.ndarray, x_left: float, y_top: float, res: float, box) -> tuple[float, int]:
    """99th percentile of the CHM cells whose centres lie in the map box (x0, y0, x1, y1); a box smaller than a cell takes
    the cell under its centre.  Returns (value, number of cells)."""
    x0, y0, x1, y1 = box
    c0 = int(np.ceil((x0 - x_left) / res - 0.5))
    c1 = int(np.floor((x1 - x_left) / res - 0.5))
    r0 = int(np.ceil((y_top - y1) / res - 0.5))
    r1 = int(np.floor((y_top - y0) / res - 0.5))
    c0, r0 = max(c0, 0), max(r0, 0)
    c1, r1 = min(c1, chm.shape[1] - 1), min(r1, chm.shape[0] - 1)
    if c1 < c0 or r1 < r0:
        c = int(np.clip(np.floor(((x0 + x1) / 2 - x_left) / res), 0, chm.shape[1] - 1))
        r = int(np.clip(np.floor((y_top - (y0 + y1) / 2) / res), 0, chm.shape[0] - 1))
        v = chm[r, c]
        return (float(v), 1) if np.isfinite(v) else (float("nan"), 0)
    vals = chm[r0:r1 + 1, c0:c1 + 1]
    vals = vals[np.isfinite(vals)]
    return (float(np.percentile(vals, 99)), int(vals.size)) if vals.size else (float("nan"), 0)


def crown_status(t: pd.DataFrame, tile_x0: float, tile_y0: float, size_m: float = 1000.0, edge_m: float = EDGE_M) -> pd.Series:
    """Why a crown is or is not a candidate: label range, distance of the box centre from the tile edge."""
    cx, cy = (t.x0 + t.x1) / 2, (t.y0 + t.y1) / 2
    inner = (cx >= tile_x0 + edge_m) & (cx <= tile_x0 + size_m - edge_m) & (cy >= tile_y0 + edge_m) & (cy <= tile_y0 + size_m - edge_m)
    return pd.Series(np.select([~np.isfinite(t.height_m), t.height_m < MIN_H, t.height_m > MAX_H, ~inner],
                               ["no_chm", "below_3m", "above_60m", "near_tile_edge"], "candidate"), index=t.index)


def box_side(h):
    """Median side (m) of the NEON crown boxes of trees of height h on the five training sites (journal 485)."""
    return BOX_A + BOX_B * np.asarray(h, float)


def chm_tops(chm: np.ndarray, res: float = 1.0, sigma_m: float = SMOOTH_SIGMA_M, min_h: float = MIN_H) -> pd.DataFrame:
    """Tree tops of a CHM grid: cells of the Gaussian-smoothed CHM that are the highest within a circle of diameter
    box_side(h) (at least one cell each side) and at least ``min_h``; one top per plateau.  Returns row, col, h_smooth."""
    from scipy import ndimage as ndi

    z = np.where(np.isfinite(chm), chm, 0.0).astype(np.float64)
    zs = ndi.gaussian_filter(z, sigma_m / res)
    radii = np.arange(1.0, 6.01, 0.5)  # metres; the radius of a cell is chosen by its height
    want = np.clip(box_side(zs) / 2.0, radii[0], radii[-1])
    k = np.searchsorted(radii, want - 1e-9)
    is_top = np.zeros(z.shape, bool)
    for i, r in enumerate(radii):
        sel = k == i
        if not sel.any():
            continue
        n = int(np.ceil(r / res))
        yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
        disk = (xx * res) ** 2 + (yy * res) ** 2 <= r ** 2
        mx = ndi.maximum_filter(zs, footprint=disk, mode="nearest")
        is_top |= sel & (zs >= mx)
    is_top &= zs >= min_h
    lab, n = ndi.label(is_top, structure=np.ones((3, 3)))
    if n == 0:
        return pd.DataFrame(columns=["row", "col", "h_smooth"])
    idx = ndi.minimum_position(-zs, lab, index=np.arange(1, n + 1))
    rows, cols = np.array(idx, int).T
    return pd.DataFrame({"row": rows, "col": cols, "h_smooth": zs[rows, cols]})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/multi_baseline.yaml", help="data and geometry settings of the rendered NEON builds")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (the GPU and the other cores train the night queue)")
    ap.add_argument("--n-per-tile", type=int, default=N_PER_TILE, help="crowns drawn per tile (the rule: 120; fewer only for a smoke test)")
    ap.add_argument("--tiles", nargs="*", default=None, help="only these tiles (smoke test)")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only: the GPU trains the night queue
    import laspy
    import rasterio
    import torch
    from rasterio.transform import from_origin
    from rasterio.windows import from_bounds

    from treeheight.config import Config
    from treeheight.data import lgia
    from treeheight.data.build import index_row, make_instance_rendered
    from treeheight.data.instances import save_instance

    torch.set_num_threads(a.threads)
    try:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:  # noqa: BLE001 - priority is a courtesy to the training queue, not needed for the result
        pass
    out = ROOT / a.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: choose a new folder (nothing is overwritten)")
    (out / "rasters").mkdir(parents=True, exist_ok=True)
    cfg = Config.from_yaml(ROOT / a.config)
    sel = pd.read_csv(ROOT / a.selection)
    if a.tiles:
        sel = sel[sel.code.isin(a.tiles)]
    raw = ROOT / a.raw
    rows, crowns_all, stats = [], [], {}
    for s in sel.itertuples():
        t0 = time.time()
        tag, x0, y0 = s.code, float(s.x0), float(s.y0)
        bounds = (x0, y0, x0 + 1000.0, y0 + 1000.0)
        las = laspy.read(str(raw / "las" / f"{tag}.las"))
        px, py, cls = np.asarray(las.x), np.asarray(las.y), np.asarray(las.classification)
        r = lgia.rasters_from_points(px, py, np.asarray(las.z), cls, res=1.0, bounds=bounds, crs=f"EPSG:{EPSG}")
        chm = np.asarray(r.chm, np.float32)
        building = np.zeros(chm.shape, bool)  # cells with at least one building point
        bsel = cls == BUILDING_CLASS
        bc = np.floor((px[bsel] - r.x0) / r.res).astype(int)
        br = np.floor((r.y0 - py[bsel]) / r.res).astype(int)
        ok = (bc >= 0) & (bc < chm.shape[1]) & (br >= 0) & (br < chm.shape[0])
        building[br[ok], bc[ok]] = True
        del las, px, py, cls
        chm_path = out / "rasters" / f"{tag}_chm_1m.tif"
        with rasterio.open(chm_path, "w", driver="GTiff", height=chm.shape[0], width=chm.shape[1], count=1, dtype="float32",
                           crs=f"EPSG:{EPSG}", transform=r.transform) as dst:
            dst.write(chm, 1)
        chm_index = pd.DataFrame([{"path": str(chm_path), "left": bounds[0], "right": bounds[2], "bottom": bounds[1], "top": bounds[3]}])
        # texture: the orthophoto window of the tile at its own 0.25 m, written with the CRS as a GeoTIFF
        with rasterio.open(raw / "ortho_v6" / f"{s.ortho}.tif") as src:
            res0 = abs(src.transform.a)
            win = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
            img = src.read(indexes=[1, 2, 3], window=win, boundless=True, fill_value=0)
            tr = from_origin(src.transform.c + win.col_off * src.transform.a, src.transform.f + win.row_off * src.transform.e, res0, res0)
        tex_path = out / "rasters" / f"{tag}_ortho_025.tif"
        with rasterio.open(tex_path, "w", driver="GTiff", height=img.shape[1], width=img.shape[2], count=3, dtype="uint8",
                           crs=f"EPSG:{EPSG}", transform=tr) as dst:
            dst.write(img.astype(np.uint8))
        tops = chm_tops(chm, r.res)
        n_building = int(building[tops.row, tops.col].sum())
        tops = tops[~building[tops.row, tops.col]].reset_index(drop=True)
        tx, ty = r.x0 + (tops.col + 0.5) * r.res, r.y0 - (tops.row + 0.5) * r.res
        half = box_side(tops.h_smooth) / 2
        crowns = pd.DataFrame({"x_top": tx, "y_top": ty, "h_smooth": tops.h_smooth, "x0": tx - half, "x1": tx + half,
                               "y0": ty - half, "y1": ty + half})
        lab = [p99_in_box(chm, r.x0, r.y0, r.res, b) for b in crowns[["x0", "y0", "x1", "y1"]].itertuples(index=False)]
        crowns["height_m"] = [v for v, _ in lab]
        crowns["n_cells"] = [n for _, n in lab]
        crowns["status"] = crown_status(crowns, x0, y0)
        cand = crowns.index[crowns.status == "candidate"].to_numpy()
        pick = np.sort(np.random.default_rng(SEED).choice(cand, size=min(a.n_per_tile, len(cand)), replace=False))
        crowns.loc[crowns.status.eq("candidate"), "status"] = "not_drawn"
        crowns.loc[pick, "status"] = "drawn"
        crowns["tile"], crowns["crown_id"] = tag, [f"LV_{tag}_{i}" for i in range(len(crowns))]
        n_ok, reasons = 0, {}
        for i in pick:
            c = crowns.loc[i]
            cx, cy = (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2
            crow = pd.Series({"cx": cx, "cy": cy, "height_m": float(c.height_m), "x0": c.x0, "y0": c.y0, "x1": c.x1, "y1": c.y1,
                              "site": "LVA", "year": int(str(s.flight)[:4]), "score": 1.0, "tile": tag,
                              "area_m2": float((c.x1 - c.x0) * (c.y1 - c.y0))})
            for j, (oa, ob) in enumerate(PAIRS):
                fa = pd.Series({"nadir_x": cx + oa[0], "nadir_y": cy + oa[1], "path": str(tex_path), "epsg": EPSG, "name": f"{tag}_A{j}"})
                fb = pd.Series({"nadir_x": cx + ob[0], "nadir_y": cy + ob[1], "path": str(tex_path), "epsg": EPSG, "name": f"{tag}_B{j}"})
                inst, why = make_instance_rendered(fa, fb, crow, tag, cfg.data, cfg.geometry, 0.10, cfg.data.patch_size, H_CAM, H_CAM,
                                                   chm_index, device="cpu")
                if inst is None:
                    reasons[why] = reasons.get(why, 0) + 1
                    continue
                inst.extra.update({"lidar_scan_date": str(s.scan_date), "ortho_flight": str(s.flight), "top_smoothed_m": float(c.h_smooth)})
                rel = f"instances/LV_{tag}/{c.crown_id}_p{j}.pt"
                save_instance(out / rel, inst)
                rows.append(index_row(rel, "test", tag, crow, H_CAM, float(inst.baseline_m), 0.10, tree_id=c.crown_id, pair_rank=j))
                n_ok += 1
        crowns_all.append(crowns)
        stats[tag] = {"flight": str(s.flight), "lidar_scan_date": str(s.scan_date), "scan_year_from_points": r.scan_year,
                      "canopy_cover_5m": float(np.mean(chm >= 5.0)), "chm_p95_m": float(np.percentile(chm, 95)),
                      "tops_detected": int(len(crowns)), "tops_on_buildings_dropped": n_building, "status": crowns.status.value_counts().to_dict(),
                      "drawn": int(len(pick)), "instances": n_ok, "rejected": reasons, "orthophoto_gsd_m": res0,
                      "minutes": round((time.time() - t0) / 60, 1)}
        print(tag, stats[tag], flush=True)
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    pd.concat(crowns_all, ignore_index=True).to_csv(out / "crowns.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps({
        "tool": "scripts/latvia_like/lgia_render.py", "argv": sys.argv[1:], "journals": [482, 485], "stats": stats, "H_cam_m": H_CAM,
        "pairs": PAIRS, "n_per_tile": a.n_per_tile, "edge_m": EDGE_M, "label": "P99 of the 1 m lidar CHM in the box",
        "height_range_m": [MIN_H, MAX_H], "tops": {"smooth_sigma_m": SMOOTH_SIGMA_M, "window": "circle of diameter box_side(h)", "min_h_m": MIN_H},
        "box_side_m": f"{BOX_A} + {BOX_B} h", "seed": SEED,
        "source": "LĢIA open data (CC BY 4.0): LAS 2013-2019, colour orthophoto cycle 6 (2016-2018, 0.25 m)"}, indent=1, default=str),
        encoding="utf-8")


if __name__ == "__main__":
    main()
