"""Inputs of the thesis's UAV protocol for one OFO plot and drone mission (journal 451).

    .venv/Scripts/python scripts/ofo/prepare_mission.py --mission 000434 --plot 0068 --split val \
        --catalog <folder with the three catalogue gpkg files of Zenodo 22731179> --out data/ofo/000434_0068 [--lines 3]

Writes into a NEW folder (nothing is overwritten):
    frames/                 the frames of the chosen flight line(s), thinned to the protocol's 80-85 % overlap and
                            undistorted with the mission's exact Metashape camera model (journal 452), named
                            L<line>_<nnn>_<original name> so that sorting keeps the flight order; EXIF kept
    camera.json             the pinhole camera of the undistorted frames (no distortion left); camera_fit.json: how
                            far the 5-coefficient OpenCV model would have been (not used)
    altitude_by_frame.csv   H of every frame = camera height - median DTM inside the plot (scale_source by_frame)
    labels.csv              one row per labelled field tree (rules of journal 451), input of build-drone-dataset;
                            labels_detail.csv adds the DeepForest score and OFO's CHM height in the box
    trees.csv               every measured live tree of the plot with the reason it is or is not labelled
    boxes.csv, frames.csv   DeepForest boxes of the labelling frames; the chosen frames with pose and H
    run_meta.json           sources, licences, settings, counts, time
The OFO files are cached once in data/ofo/_cache/<mission>/ (never overwritten).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ofo_lib as lib  # noqa: E402

BUCKET = "https://js2.jetstream-cloud.org:8001/ofo-public/drone/missions_03"
ROOT = Path(__file__).resolve().parents[2]
TARGET_GSD_M = 0.10
MIN_SCORE = 0.4  # journal 453: chosen on the development plot from the CHM agreement of the labels, before any model run
N_SUCCESSORS = 2  # the protocol's pairs need frames +1 and +2 of the same line
CHM_RADIUS_M = 12.0  # CHM cells searched around a tree for the highest one inside its box


def fetch(url: str, dest: Path) -> Path | None:
    """Download ``url`` once into ``dest``; None when the file is not in the bucket."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    tmp.rename(dest)
    return dest


def git_head() -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    d = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
    return r.stdout.strip() + (" (uncommitted changes)" if d.stdout.strip() else "")


def inside(uv: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.isfinite(uv[:, 0]) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)


def choose_lines(cams: pd.DataFrame, n: int, spacing_m: float) -> list[int]:
    """The ``n`` flight lines passing closest to the plot centre, at least ``spacing_m`` apart (distance between their
    frames nearest to the plot centre)."""
    nearest = cams[cams.line >= 0].sort_values("d_plot").drop_duplicates("line")
    chosen: list[tuple[int, float, float]] = []
    for r in nearest.itertuples():
        if len(chosen) >= n:
            break
        if all(np.hypot(r.x - x, r.y - y) >= spacing_m for _, x, y in chosen):
            chosen.append((int(r.line), r.x, r.y))
    return [c[0] for c in chosen]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mission", required=True)
    ap.add_argument("--plot", required=True)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lines", type=int, default=1, help="flight lines to use: 1 (test plots) or more for a large plot")
    ap.add_argument("--line-spacing-m", type=float, default=40.0, help="least distance between the chosen lines")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask as rio_mask
    from rasterio.windows import from_bounds
    from shapely.geometry import Point

    t0 = time.time()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: choose a new folder (nothing is overwritten)")
    m = a.mission
    cache = ROOT / "data" / "ofo" / "_cache" / m
    base = f"{BUCKET}/{m}"
    sources = {
        "cameras": f"{base}/photogrammetry_03/full/{m}_cameras.xml",
        "dtm": f"{base}/photogrammetry_03/full/{m}_dtm-ptcloud.tif",
        "chm": f"{base}/photogrammetry_03/full/{m}_chm-ptcloud.tif",
        "shift": f"{base}/photogrammetry_03/ground-reference-shifts/{m}_{a.plot}_ground-reference-shift.csv",
        "images": f"{base}/images/{m}_images.zip",
    }
    files = {k: fetch(u, cache / u.rsplit("/", 1)[1]) for k, u in sources.items() if k != "images"}
    if files["cameras"] is None or files["dtm"] is None:
        raise SystemExit(f"mission {m}: cameras.xml or the DTM is missing in the bucket")
    out.mkdir(parents=True, exist_ok=True)

    # ---- all aligned cameras of the mission (a mission may carry one calibration per sub-flight, journal 456)
    sensors, chunk, cams = lib.parse_cameras_xml(files["cameras"])
    cams["member"] = [lbl.split(f"{m}_images/", 1)[-1] for lbl in cams.label]
    cams = cams.sort_values("member").reset_index(drop=True)  # OFO names <mission>-<part>_<number>: capture order

    # ---- plot, DTM, measured live trees; tree top = shifted stem position, DTM ground + field height
    dtm = rasterio.open(files["dtm"])
    epsg = dtm.crs.to_epsg()
    plots = gpd.read_file(Path(a.catalog) / "ofo_ground-reference_plots.gpkg")
    plot = plots[plots.plot_id == a.plot].to_crs(epsg)
    if plot.empty:
        raise SystemExit(f"plot {a.plot} not in the catalogue")
    poly = plot.geometry.iloc[0]
    arr, _ = rio_mask(dtm, [poly], crop=True, filled=False)
    ground = np.ma.masked_equal(arr[0], dtm.nodata) if dtm.nodata is not None else arr[0]
    z_plot = float(np.ma.median(ground))
    trees = gpd.read_file(Path(a.catalog) / "ofo_ground-reference_trees.gpkg")
    trees = trees[trees.plot_id == a.plot].to_crs(epsg).copy()
    trees["height"] = pd.to_numeric(trees["height"], errors="coerce")
    trees = trees[(trees.height > 0) & trees.live_dead.astype(str).str.upper().str.startswith("L")].reset_index(drop=True)
    shift = (0.0, 0.0)
    if files["shift"] is not None:
        sh = pd.read_csv(files["shift"]).iloc[0]
        if str(sh.shift_CRS).upper() == f"EPSG:{epsg}":
            shift = (float(sh.estimated_shift_x), float(sh.estimated_shift_y))
    trees["x"] = trees.geometry.x + shift[0]
    trees["y"] = trees.geometry.y + shift[1]
    trees["z_ground"] = [float(v[0]) for v in dtm.sample(list(zip(trees.x, trees.y)))]
    if dtm.nodata is not None:
        trees.loc[trees.z_ground == dtm.nodata, "z_ground"] = np.nan
    trees["z_top"] = trees.z_ground + trees.height
    trees["tree_id"] = [f"{a.plot}_{i:05d}" for i in range(len(trees))]
    trees["dist_edge"] = [poly.boundary.distance(Point(x, y)) * (1 if poly.contains(Point(x, y)) else -1) for x, y in zip(trees.x, trees.y)]
    trees = trees[np.isfinite(trees.z_top)].reset_index(drop=True)
    tops_ecef = lib.to_ecef(trees[["x", "y", "z_top"]].to_numpy(float), epsg)

    # ---- flight lines, the line(s) over the plot, thinning to the protocol's overlap
    cams = lib.camera_centres(cams, chunk, epsg)
    cams["line"] = lib.split_lines(cams)
    cams["d_plot"] = np.hypot(cams.x - poly.centroid.x, cams.y - poly.centroid.y)
    chosen = choose_lines(cams, a.lines, a.line_spacing_m)
    # ---- camera: the calibration of the chosen line(s); frames are undistorted with Metashape's exact model
    # (journal 452) and camera.json is the resulting pinhole camera
    sensor_id = cams[cams.line.isin(chosen)].sensor_id.value_counts().index[0]
    chosen = [ln for ln in chosen if cams[cams.line == ln].sensor_id.value_counts().index[0] == sensor_id]
    s = sensors[sensor_id]
    # the size of the images themselves (one header of the chosen line): a wrongly stored width is fixed (journal 471)
    import io

    from PIL import Image

    zf, remote = lib.open_remote_zip(sources["images"])
    first = cams[cams.line.isin(chosen) & (cams.sensor_id == sensor_id)].member.iloc[0]
    with zf.open(first) as fh, Image.open(io.BytesIO(fh.read(1 << 18))) as im:
        s, sensor_fix = lib.fix_sensor_width(s, *im.size)
    if sensor_fix:
        print(f"sensor {sensor_id}: stored {sensor_fix['stored_size']}, images {sensor_fix['image_size']}; principal point kept, "
              f"cx {sensor_fix['cx_stored']:+.1f} -> {sensor_fix['cx_fixed']:+.1f} px")
    camera = lib.pinhole_camera(s)
    _, fit = lib.fit_opencv_camera(s)
    fit["used"] = False
    fit["note"] = "frames undistorted with the exact Metashape model instead (author's choice, journal 452)"
    (out / "camera.json").write_text(json.dumps(camera, indent=2) + "\n", encoding="utf-8")
    (out / "camera_fit.json").write_text(json.dumps(fit, indent=2, default=float) + "\n", encoding="utf-8")
    map_x, map_y = lib.undistort_maps(s)
    print(f"camera: sensor {sensor_id} of {len(sensors)}, f {s.f:.1f} px, {s.width}x{s.height}; exact undistortion (the OpenCV "
          f"5-coefficient fit would be off by up to {fit['max_error_px']:.2f} px, not used)")
    series, thinning = [], {}
    for ln in chosen:
        mine = cams[(cams.line == ln) & (cams.sensor_id == sensor_id)].reset_index(drop=True)
        poses = list(mine["pose"])
        ov = [lib.front_overlap(lib.to_ecef(np.array([[mine.x[i], mine.y[i], z_plot]]), epsg), poses[i], poses[i + 1], chunk, s)
              for i in range(len(mine) - 1) if mine.d_plot[i] < 150]
        k, ov_k = lib.thinning_factor(float(np.median(ov)))
        i0 = int(mine.d_plot.idxmin())
        keep = mine.iloc[i0 % k::k].reset_index(drop=True)
        sees = [bool(inside(lib.pinhole_project(lib.ecef_to_camera(tops_ecef, p, chunk), camera), s.width, s.height).any())
                for p in keep["pose"]]
        idx = [i for i, v in enumerate(sees) if v]
        if not idx:
            continue
        keep = keep.iloc[idx[0]:min(len(keep) - 1, idx[-1] + N_SUCCESSORS) + 1].reset_index(drop=True)
        keep["seq"] = range(len(keep))
        keep["frame"] = [f"L{ln:02d}_{j:03d}_{n}" for j, n in zip(keep["seq"], keep["name"])]
        keep["eligible"] = keep["seq"] <= len(keep) - 1 - N_SUCCESSORS
        thinning[int(ln)] = {"k": k, "overlap_neighbours": float(np.median(ov)), "overlap_thinned": ov_k, "frames": int(len(keep))}
        series.append(keep)
    if not series:
        raise SystemExit("no flight line sees the plot")
    frames = pd.concat(series, ignore_index=True)
    frames["H_m"] = frames["z"] - z_plot
    print(f"lines {chosen}: {thinning}")

    # ---- the labelling frame of every tree: its top closest to the image centre, among frames with two successors
    uv_all = {f: lib.pinhole_project(lib.ecef_to_camera(tops_ecef, p, chunk), camera) for f, p in zip(frames["frame"], frames["pose"])}
    best = np.full(len(trees), None, object)
    best_d = np.full(len(trees), np.inf)
    for f in frames.loc[frames.eligible, "frame"]:
        uv = uv_all[f]
        d = np.hypot(uv[:, 0] - s.width / 2, uv[:, 1] - s.height / 2)
        better = inside(uv, s.width, s.height) & (d < best_d)
        best[better], best_d[better] = f, d[better]
    trees["label_frame"] = best
    trees["visible"] = lib.visible_from_above(trees[["x", "y"]].to_numpy(float), trees.height.to_numpy(float))
    trees["status"] = np.where(trees.height < lib.MIN_TREE_HEIGHT_M, "below_3m",
                               np.where(trees.dist_edge < lib.BOUNDARY_M, "near_edge",
                                        np.where(~trees.visible, "under_taller_neighbour",
                                                 np.where(pd.isna(trees.label_frame), "no_frame", "candidate"))))

    # ---- frames out of the remote archive (only these files are downloaded), undistorted exactly, EXIF kept
    import cv2

    fdir = out / "frames"  # zf, remote: the archive opened above for the image size
    fdir.mkdir()
    for f, member in zip(frames["frame"], frames["member"]):
        with Image.open(io.BytesIO(zf.read(member))) as im:
            exif = im.info.get("exif", b"")
            rgb = np.asarray(im.convert("RGB"))
        if rgb.shape[:2] != (s.height, s.width):
            raise SystemExit(f"{member}: {rgb.shape[1]}x{rgb.shape[0]}, the calibration is for {s.width}x{s.height}")
        und = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        Image.fromarray(und).save(fdir / f, quality=95, exif=exif)
    mb = sum(p.stat().st_size for p in fdir.iterdir()) / 1e6
    print(f"{len(frames)} frames downloaded ({mb:.0f} MB, {remote.n_requests} range requests)")
    frames[["frame", "H_m"]].assign(scale_source="by_frame").to_csv(out / "altitude_by_frame.csv", index=False)

    # ---- DeepForest on the labelling frames; each box takes its tallest field tree (journal 451)
    from deepforest import main as df_main

    from treeheight.inference.drone import load_rgb

    model = df_main.deepforest()
    model.load_model(model_name="weecology/deepforest-tree")
    model.create_trainer(logger=False, enable_progress_bar=False)
    candidates = trees[trees.status == "candidate"]
    rows, box_rows = [], []
    for f, grp in candidates.groupby("label_frame"):
        h_m = float(frames.loc[frames.frame == f, "H_m"].iloc[0])
        down = TARGET_GSD_M / (h_m / s.f)  # native GSD -> 0.10 m, as the thesis data
        img = load_rgb(fdir / f)
        small = cv2.resize(img, None, fx=1 / down, fy=1 / down, interpolation=cv2.INTER_AREA)
        preds = model.predict_tile(image=np.ascontiguousarray(small), patch_size=400, patch_overlap=0.1)
        if preds is None or len(preds) == 0:
            continue
        preds = preds[preds["score"] >= MIN_SCORE]
        boxes = pd.DataFrame({"x0": preds.xmin * down, "y0": preds.ymin * down, "x1": preds.xmax * down, "y1": preds.ymax * down,
                              "score": preds.score}).reset_index(drop=True)
        box_rows.append(boxes.assign(frame=f))
        uv = uv_all[f]
        tops = pd.DataFrame({"tree_id": trees.tree_id, "u": uv[:, 0], "v": uv[:, 1], "height": trees.height})
        tops = tops[np.isfinite(tops.u)]
        got = lib.assign_boxes(tops, boxes, labelled=set(grp.tree_id), eligible=set(candidates.tree_id))
        rows.append(got.assign(frame=f))
    labels = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["tree_id", "x", "y", "x0", "y0", "x1", "y1", "score", "frame"])
    (pd.concat(box_rows, ignore_index=True) if box_rows else pd.DataFrame()).to_csv(out / "boxes.csv", index=False)
    tinfo = trees.set_index("tree_id")
    labels["height_m"] = labels.tree_id.map(tinfo.height)
    labels["species"] = labels.tree_id.map(tinfo.species_code)
    labels["plot"] = a.plot
    labels["split"] = a.split
    trees.loc[trees.tree_id.isin(labels.tree_id), "status"] = "labelled"
    trees.loc[trees.status == "candidate", "status"] = "not_tallest_or_no_box"

    # ---- OFO's photogrammetric CHM: the highest cell whose top projects into the tree's box (descriptive reference)
    if files["chm"] is not None and len(labels):
        chm = rasterio.open(files["chm"])
        pose_of = dict(zip(frames["frame"], frames["pose"]))
        chm_max = []
        for r in labels.itertuples():
            t = tinfo.loc[r.tree_id]
            win = from_bounds(t.x - CHM_RADIUS_M, t.y - CHM_RADIUS_M, t.x + CHM_RADIUS_M, t.y + CHM_RADIUS_M, chm.transform)
            vals = chm.read(1, window=win, boundless=True, fill_value=np.nan).astype(float)
            if chm.nodata is not None:
                vals[vals == chm.nodata] = np.nan
            gnd = dtm.read(1, window=from_bounds(*rasterio.windows.bounds(win, chm.transform), dtm.transform), out_shape=vals.shape,
                           boundless=True, fill_value=np.nan).astype(float)
            rr, cc = np.nonzero(np.isfinite(vals) & (vals >= 1.0) & np.isfinite(gnd))
            if not len(rr):
                chm_max.append(np.nan)
                continue
            xs, ys = rasterio.transform.xy(chm.window_transform(win), rr, cc)
            pts = np.c_[xs, ys, gnd[rr, cc] + vals[rr, cc]]
            uv = lib.pinhole_project(lib.ecef_to_camera(lib.to_ecef(pts, epsg), pose_of[r.frame], chunk), camera)
            inb = (uv[:, 0] >= r.x0) & (uv[:, 0] <= r.x1) & (uv[:, 1] >= r.y0) & (uv[:, 1] <= r.y1)
            chm_max.append(float(vals[rr, cc][inb].max()) if inb.any() else np.nan)
        labels["chm_max_m"] = chm_max

    cols = ["frame", "x", "y", "height_m", "x0", "y0", "x1", "y1", "tree_id", "species", "plot", "split"]
    labels[cols].to_csv(out / "labels.csv", index=False)
    labels.to_csv(out / "labels_detail.csv", index=False)
    pd.DataFrame(trees.drop(columns=["geometry"])).to_csv(out / "trees.csv", index=False)
    frames.drop(columns=["pose"]).to_csv(out / "frames.csv", index=False)

    pm = plot.drop(columns="geometry").iloc[0]
    meta = {
        "tool": "scripts/ofo/prepare_mission.py", "journal": 451, "argv": sys.argv[1:], "git": git_head(),
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"), "seconds": round(time.time() - t0, 1),
        "sources": sources, "zenodo_catalogue": "https://zenodo.org/records/22731179",
        "licence_images": "CC BY 4.0 (OFO drone missions)", "licence_field": str(pm.get("license", "")),
        "project": str(pm.project_name), "survey_date": str(pm.survey_date), "crs": f"EPSG:{epsg}",
        "plot_ground_median_m": z_plot, "shift_applied_m": shift, "camera": camera,
        "undistortion": "exact Metashape model, frames re-encoded as JPEG quality 95 (journal 452)",
        "opencv_fit_not_used": {k: fit[k] for k in ("max_error_px", "rms_error_px")},
        "sensor": s.__dict__, "sensor_fix": sensor_fix, "sensor_id": sensor_id, "n_sensors": len(sensors), "lines": chosen, "thinning": thinning, "frames": int(len(frames)), "frames_mb": round(mb, 1),
        "H_m": {"min": float(frames.H_m.min()), "median": float(frames.H_m.median()), "max": float(frames.H_m.max())},
        "trees_measured_live": int(len(trees)), "status_counts": trees.status.value_counts().to_dict(), "labelled": int(len(labels)),
        "deepforest": {"model": "weecology/deepforest-tree", "min_score": MIN_SCORE, "gsd_m": TARGET_GSD_M, "patch_size": 400},
        "rules": {"min_height_m": lib.MIN_TREE_HEIGHT_M, "edge_m": lib.BOUNDARY_M, "overlap_target": lib.OVERLAP_TARGET,
                  "successors": N_SUCCESSORS, "visible_radius_m": lib.VISIBLE_RADIUS_M, "journal": "451, 453"},
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("frames", "frames_mb", "lines", "trees_measured_live", "status_counts", "labelled", "seconds")},
                     default=str))


if __name__ == "__main__":
    main()
