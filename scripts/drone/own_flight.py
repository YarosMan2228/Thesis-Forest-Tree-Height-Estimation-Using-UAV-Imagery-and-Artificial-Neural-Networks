"""Own flight against an ALS reference in one place (journal 581-585): the steps that were run by hand for the park and
Ķīpsala flights of 17.10.2026, with the same rules.

    prepare  : series from the XMP (one height, one heading, nadir), ALS rasters (DTM, CHM 0.25 m) around them, tree tops
               (local CHM maxima >= 3 m, 4 m apart, height = CHM max within 1 m), labels (top projected into the frame of
               the series where it is closest to the centre; GPS position, gimbal yaw, barometric height, f = 1906.25 px),
               altitude_by_frame (baro_only) and crop sheets for the visual check before any prediction.
    evaluate : build-drone-dataset (--target-gsd 0.10 --align ground --pair-steps 1 2 --allow-baro), evaluate-drone of the
               frozen T2-R and weight mix (--z0-mode zero), K2 (ramp 15-20 m) and the tree metrics.

    .venv/Scripts/python scripts/drone/own_flight.py prepare --frames <raw folder> --las <tile.las ...> --out runs/<flight>
    (check the crop sheets, write <out>/visual_check.csv: crop_idx,visual = crown | edge | empty)
    .venv/Scripts/python scripts/drone/own_flight.py evaluate --out runs/<flight>

Nothing is overwritten: every step refuses an existing output.  Coordinates stay in runs/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

F_PX = 1906.25
RES = 0.25
T2R = "runs/render_hybrid_tex_s0/best.pt"
MIX = "runs/wise_tall_a050/best.pt"
SERIES_RULES = dict(climb_m=1.0, turn_deg=10.0, gap_s=90.0, nadir_deg=1.0, min_frames=8)
# take-off position (journal 631): the latest frame below 5 m (any gimbal pitch) at most 25 min before the series and with
# no pause > 5 min between it and the series (a longer pause = landing, another flight); of its cluster (frames within
# 120 s) the lowest one.  RelativeAltitude is counted from that point.
TAKEOFF_RULES = dict(max_H=5.0, max_gap_s=1500.0, cluster_s=120.0, max_pause_s=300.0)


# ----------------------------------------------------------------------------- frames and series
def _xmp(raw: bytes, key: str):
    m = re.search((key + r'="([^"]+)"').encode(), raw)
    return float(m.group(1)) if m else None


def read_frames(folder: Path) -> pd.DataFrame:
    from pyproj import Transformer
    from PIL import ExifTags, Image

    tr = Transformer.from_crs(4326, 3059, always_xy=True)
    rows = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg"):
            continue
        raw = p.read_bytes()[:400_000]
        lat, lon = _xmp(raw, "drone-dji:GpsLatitude"), _xmp(raw, "drone-dji:GpsLongitude")
        with Image.open(p) as im:
            ex = {ExifTags.TAGS.get(k, k): v for k, v in im.getexif().get_ifd(0x8769).items()}
        x, y = tr.transform(lon, lat) if None not in (lat, lon) else (np.nan, np.nan)
        # journal 643: the Neo 2 gimbal has no yaw axis - the camera heading is FlightYawDegree (image motion vs GPS track
        # agrees within 0-2 deg on 13 series); GimbalYawDegree is offset by 10-37 deg per flight.  Labels before 643 used it.
        gy, fy = _xmp(raw, "drone-dji:GimbalYawDegree"), _xmp(raw, "drone-dji:FlightYawDegree")
        rows.append(dict(frame=p.name, time=pd.to_datetime(str(ex.get("DateTimeOriginal", "")), format="%Y:%m:%d %H:%M:%S", errors="coerce"),
                         x=x, y=y, H=_xmp(raw, "drone-dji:RelativeAltitude"), pitch=_xmp(raw, "drone-dji:GimbalPitchDegree"),
                         yaw=fy if fy is not None else gy, gimbal_yaw=gy))
    return pd.DataFrame(rows)


def split_series(fr: pd.DataFrame, rules=SERIES_RULES) -> pd.DataFrame:
    """Consecutive nadir frames with the same height and heading; a climb, turn or pause starts a new series."""
    fr = fr.sort_values("frame").reset_index(drop=True).copy()
    sid, cur, prev = [], -1, None
    for r in fr.itertuples():
        # journal 643: the split keeps GimbalYawDegree so that every earlier series has the same frames
        nadir = r.pitch is not None and abs(r.pitch + 90.0) <= rules["nadir_deg"]
        new = prev is None or not nadir or abs(r.H - prev.H) > rules["climb_m"] or \
            abs((r.gimbal_yaw - prev.gimbal_yaw + 180) % 360 - 180) > rules["turn_deg"] or (r.time - prev.time).total_seconds() > rules["gap_s"]
        cur += 1 if new else 0
        sid.append(cur if nadir else -1)
        prev = r
    fr["series_id"] = sid
    n = fr[fr.series_id >= 0].groupby("series_id").size()
    keep = n[n >= rules["min_frames"]].index
    fr["series"] = [f"s{int(s):02d}_{fr.H[fr.series_id == s].median():.0f}m" if s in keep else "" for s in fr.series_id]
    return fr


# ----------------------------------------------------------------------------- reference
def lidar_rasters(las_paths, cx, cy, half):
    import laspy
    from scipy import ndimage as ndi
    from scipy.interpolate import griddata

    xs, ys, zs, cs = [], [], [], []
    for p in las_paths:
        l = laspy.read(p)
        x, y = np.asarray(l.x), np.asarray(l.y)
        m = (abs(x - cx) < half + 10) & (abs(y - cy) < half + 10)
        xs.append(x[m]); ys.append(y[m]); zs.append(np.asarray(l.z)[m]); cs.append(np.asarray(l.classification)[m])
    x, y, z, c = map(np.concatenate, (xs, ys, zs, cs))
    x0, y1, n = cx - half, cy + half, int(2 * half / RES)
    col, row = ((x - x0) / RES).astype(int), ((y1 - y) / RES).astype(int)
    ok = (col >= 0) & (col < n) & (row >= 0) & (row < n)
    g = (c == 2) & ok
    gx, gy = np.meshgrid(x0 + (np.arange(n) + .5) * RES, y1 - (np.arange(n) + .5) * RES)
    dtm = griddata((x[g], y[g]), z[g], (gx, gy), method="linear")
    dtm = np.where(np.isnan(dtm), griddata((x[g], y[g]), z[g], (gx, gy), method="nearest"), dtm)
    v = ok & np.isin(c, [2, 3, 4, 5])
    dsm = np.full((n, n), -np.inf); np.maximum.at(dsm, (row[v], col[v]), z[v]); dsm[np.isinf(dsm)] = np.nan
    bld = np.zeros((n, n), bool); b = ok & (c == 6); bld[row[b], col[b]] = True; bld = ndi.binary_dilation(bld, iterations=4)
    filled = np.where(np.isnan(dsm), ndi.maximum_filter(np.nan_to_num(dsm, nan=-1e9), 5), dsm); filled[filled < -1e8] = np.nan
    chm = np.clip(np.nan_to_num(filled - dtm, nan=0.0), 0, None); chm[bld] = 0
    return dict(dtm=dtm.astype(np.float32), chm=chm.astype(np.float32), x0=x0, y1=y1, res=RES, n=n)


def tree_tops(R) -> pd.DataFrame:
    from scipy import ndimage as ndi

    chm = R["chm"].astype(np.float64); res = R["res"]
    med = ndi.median_filter(chm, 3); chm = np.where(chm > med + 3, med, chm)
    rad = int(round(2 / res)); fp = np.hypot(*np.mgrid[-rad:rad + 1, -rad:rad + 1]) <= rad
    peak = (chm == ndi.maximum_filter(chm, footprint=fp)) & (chm >= 3)
    rr, cc = np.nonzero(peak); order = np.argsort(-chm[rr, cc]); keep = []; min_d2 = (4 / res) ** 2
    for i in order:
        if all((rr[i] - rr[j]) ** 2 + (cc[i] - cc[j]) ** 2 >= min_d2 for j in keep):
            keep.append(i)
    r1 = int(round(1 / res)); mx = ndi.maximum_filter(chm, footprint=np.hypot(*np.mgrid[-r1:r1 + 1, -r1:r1 + 1]) <= r1)
    rows = [dict(tree_id=f"L{k:04d}", x=round(R["x0"] + (cc[i] + .5) * res, 2), y=round(R["y1"] - (rr[i] + .5) * res, 2),
                 h_ref=round(float(mx[rr[i], cc[i]]), 2), z_ground=round(float(R["dtm"][rr[i], cc[i]]), 2))
            for k, i in enumerate(sorted(keep, key=lambda i: (rr[i], cc[i])))]
    return pd.DataFrame(rows)


def project(f, X, Y, zrel, hc):
    """ground offset (X - x, Y - y) of a point zrel above the camera's ground -> pixel; image up = gimbal yaw."""
    s = (hc - zrel) / F_PX; de, dn = X - f.x, Y - f.y; a = math.radians(f.yaw)
    return 2000 + (math.cos(a) * de - math.sin(a) * dn) / s, 1500 + (-math.sin(a) * de - math.cos(a) * dn) / s


def make_labels(fs: pd.DataFrame, tops: pd.DataFrame, margin=150, z_takeoff: float | None = None):
    """``z_takeoff`` (DTM at the take-off point, journal 631): the camera is at z_takeoff + H; without it the median ground
    of the tops stands in for the take-off elevation (flat parks, journals 581-604)."""
    inside = tops[(tops.x > fs.x.min() - 60) & (tops.x < fs.x.max() + 60) & (tops.y > fs.y.min() - 60) & (tops.y < fs.y.max() + 60)]
    zopen = float(z_takeoff) if z_takeoff is not None else (float(np.median(inside.z_ground)) if len(inside) else 0.0)
    ny = np.quantile(fs.y, [1 / 3, 2 / 3]); rows = []
    for t in inside.itertuples():
        best = None
        for f in fs.iloc[:-1].itertuples():
            hc = f.H - (t.z_ground - zopen)
            if hc - t.h_ref < 3:
                continue
            u, v = project(f, t.x, t.y, t.h_ref, hc)
            if margin <= u < 4000 - margin and margin <= v < 3000 - margin:
                d = math.hypot(u - 2000, v - 1500)
                if best is None or d < best[0]:
                    best = (d, f.frame, u, v)
        if best:
            plot = "south" if t.y < ny[0] else ("centre" if t.y < ny[1] else "north")
            rows.append(dict(frame=best[1], x=round(best[2], 1), y=round(best[3], 1), height_m=t.h_ref, tree_id=t.tree_id,
                             species="unknown", plot=plot, split="test"))
    return pd.DataFrame(rows, columns=["frame", "x", "y", "height_m", "tree_id", "species", "plot", "split"]), zopen


# ----------------------------------------------------------------------------- relief (journal 631)
def takeoff_for(fr: pd.DataFrame, t_start, rules=TAKEOFF_RULES):
    """row of the take-off frame of the flight that shot a series starting at ``t_start`` (None if no low frame)."""
    dt = (t_start - fr.time).dt.total_seconds()
    low = fr[(fr.H < rules["max_H"]) & fr.x.notna() & (dt >= 0) & (dt <= rules["max_gap_s"])]
    if low.empty:
        return None
    t_low = low.time.max()
    between = fr.time[(fr.time >= t_low) & (fr.time <= t_start)].sort_values()
    if between.diff().dt.total_seconds().max() > rules["max_pause_s"]:
        return None
    c = low[(t_low - low.time).dt.total_seconds() <= rules["cluster_s"]]
    return c.loc[c.H.idxmin()]


def ground_z(las_paths, x, y, r=3.0, min_pts=5):
    """median elevation of the ground points (class 2) within ``r`` m of (x, y); None outside the lidar."""
    import laspy

    zs = []
    for p in las_paths:
        with laspy.open(p) as fh:
            h = fh.header
            if not (h.mins[0] - r <= x <= h.maxs[0] + r and h.mins[1] - r <= y <= h.maxs[1] + r):
                continue
        l = laspy.read(p)
        m = (np.asarray(l.classification) == 2) & (np.hypot(np.asarray(l.x) - x, np.asarray(l.y) - y) <= r)
        zs.append(np.asarray(l.z)[m])
    z = np.concatenate(zs) if zs else np.array([])
    return float(np.median(z)) if len(z) >= min_pts else None


def frame_planes(fs: pd.DataFrame, R, f_px=F_PX, min_open=400) -> pd.DataFrame:
    """per frame: plane z = a + b (x - x_f) + c (y - y_f) fitted to the DTM of the open ground (CHM < 1 m) in a disc of half
    the short frame side around the nadir point - the ground the pair homography locks to.  Fewer than ``min_open`` open
    cells (25 m2): all DTM cells of the disc."""
    n, res = R["n"], R["res"]
    rows = []
    for f in fs.itertuples():
        rad = 0.5 * 3000 * f.H / f_px
        c0, c1 = max(0, int((f.x - rad - R["x0"]) / res)), min(n, int((f.x + rad - R["x0"]) / res) + 1)
        r0, r1 = max(0, int((R["y1"] - f.y - rad) / res)), min(n, int((R["y1"] - f.y + rad) / res) + 1)
        X, Y = np.meshgrid(R["x0"] + (np.arange(c0, c1) + .5) * res - f.x, R["y1"] - (np.arange(r0, r1) + .5) * res - f.y)
        dtm, chm = R["dtm"][r0:r1, c0:c1], R["chm"][r0:r1, c0:c1]
        disc = np.hypot(X, Y) <= rad
        m, src = disc & (chm < 1.0), "open_ground"
        if m.sum() < min_open:
            m, src = disc, "all_ground"
        coef, *_ = np.linalg.lstsq(np.c_[np.ones(m.sum()), X[m], Y[m]], dtm[m].astype(np.float64), rcond=None)
        rms = float(np.sqrt(np.mean((dtm[m] - (coef[0] + coef[1] * X[m] + coef[2] * Y[m])) ** 2)))
        rows.append(dict(frame=f.frame, x=f.x, y=f.y, plane_z=round(float(coef[0]), 3), plane_b=float(coef[1]), plane_c=float(coef[2]),
                         tilt_deg=round(float(np.degrees(np.arctan(np.hypot(coef[1], coef[2])))), 2), n_cells=int(m.sum()),
                         rms_m=round(rms, 2), source=src))
    return pd.DataFrame(rows)


def label_terrain(lab: pd.DataFrame, tops: pd.DataFrame, planes: pd.DataFrame) -> pd.DataFrame:
    """r = ground under the top - plane of its label frame: what z0-mode zero adds to the predicted height (journal 631)."""
    t = lab[["frame", "tree_id"]].merge(tops[["tree_id", "x", "y", "z_ground"]], on="tree_id").merge(
        planes[["frame", "x", "y", "plane_z", "plane_b", "plane_c"]].rename(columns={"x": "fx", "y": "fy"}), on="frame")
    t["plane_at_tree"] = t.plane_z + t.plane_b * (t.x - t.fx) + t.plane_c * (t.y - t.fy)
    t["r_m"] = (t.z_ground - t.plane_at_tree).round(3)
    return t[["tree_id", "frame", "z_ground", "plane_at_tree", "r_m"]]


def crop_sheets(folder: Path, lab: pd.DataFrame, out: Path):
    import cv2

    cache, tiles = {}, []
    for i, t in lab.reset_index(drop=True).iterrows():
        if t.frame not in cache:
            cache[t.frame] = cv2.imdecode(np.fromfile(str(folder / t.frame), np.uint8), 1)
        h = 300; pad = cv2.copyMakeBorder(cache[t.frame], h, h, h, h, cv2.BORDER_CONSTANT)
        c = pad[int(t.y):int(t.y) + 2 * h, int(t.x):int(t.x) + 2 * h].copy(); cv2.circle(c, (h, h), 40, (0, 0, 255), 3)
        c = cv2.resize(c, (240, 240)); cv2.rectangle(c, (0, 0), (120, 22), (0, 0, 0), -1)
        cv2.putText(c, f"#{i} {t.height_m:.0f}m", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1); tiles.append(c)
    while len(tiles) % 10:
        tiles.append(np.zeros((240, 240, 3), np.uint8))
    rows = [np.hstack(tiles[k:k + 10]) for k in range(0, len(tiles), 10)]
    for s in range(0, len(rows), 3):
        cv2.imwrite(str(out / f"crops_{s // 3}.jpg"), np.vstack(rows[s:s + 3]))


def exclude_near(tops: pd.DataFrame, used: pd.DataFrame | None, radius: float = 3.0) -> pd.DataFrame:
    """drop tops within ``radius`` m of tops already labelled on earlier flights (journal 600: the test trees must be new)."""
    if used is None or used.empty or tops.empty:
        return tops
    from scipy.spatial import cKDTree
    d, _ = cKDTree(used[["x", "y"]].values).query(tops[["x", "y"]].values)
    return tops[d > radius].reset_index(drop=True)


def labelled_tops(series_dirs) -> pd.DataFrame:
    """x, y of the tops that entered the labels of earlier series (tree_tops.csv rows whose tree_id is in labels.csv)."""
    parts = []
    for d in series_dirs:
        d = Path(d)
        t, lab = pd.read_csv(d / "tree_tops.csv"), pd.read_csv(d / "labels.csv")
        parts.append(t[t.tree_id.isin(lab.tree_id)][["x", "y"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["x", "y"])


def prepare(frames: Path, las, out: Path, exclude_dirs=(), used_tops: pd.DataFrame | None = None, terrain: bool = False):
    """``terrain`` (relief sites, journal 631): take-off elevation from the lidar ground at the take-off frame, the camera
    height in altitude_by_frame = H + z_takeoff - ground plane of the frame (terrain.csv), label_terrain.csv; a series
    without a take-off frame keeps the barometric H and the median ground of the tops (flagged in the summary)."""
    if out.exists():
        raise FileExistsError(f"{out} exists: choose a new folder")
    out.mkdir(parents=True)
    fr = split_series(read_frames(frames))
    fr.drop(columns=["x", "y"]).to_csv(out / "frames.csv", index=False)
    summary = {}
    for s, fs in fr[fr.series != ""].groupby("series"):
        d = out / s; (d / "frames").mkdir(parents=True)
        for f in fs.frame:
            shutil.copy2(frames / f, d / "frames" / f)
        cx, cy = float(fs.x.mean()), float(fs.y.mean())
        half = float(max(fs.x.max() - fs.x.min(), fs.y.max() - fs.y.min()) / 2 + 1.2 * fs.H.max() + 20)
        R = lidar_rasters(las, cx, cy, half)
        np.savez_compressed(d / "lidar.npz", dtm=R["dtm"], chm=R["chm"])
        tops = tree_tops(R)
        n_all = len(tops)
        parts = [u for u in (labelled_tops(exclude_dirs) if exclude_dirs else None, used_tops) if u is not None]
        used = pd.concat(parts, ignore_index=True) if parts else None
        tops = exclude_near(tops, used)
        tops.to_csv(d / "tree_tops.csv", index=False)
        z_to, extra, H_cam = None, {}, fs.H
        if terrain:
            tk = takeoff_for(fr, fs.time.min())
            z_to = ground_z(las, tk.x, tk.y) if tk is not None else None
            planes = frame_planes(fs, R)
            if z_to is not None:
                planes["H_baro"] = fs.H.values
                planes["z_takeoff"] = z_to
                planes["H_m"] = (planes.H_baro + z_to - planes.plane_z).round(3)
                H_cam = planes.H_m
            planes.to_csv(d / "terrain.csv", index=False)
            extra = dict(takeoff_frame=None if tk is None else tk.frame, z_takeoff=z_to,
                         takeoff_to_series_m=None if tk is None else round(float(np.hypot(tk.x - cx, tk.y - cy)), 1),
                         altitude="baro+takeoff-plane" if z_to is not None else "baro (NO take-off frame/lidar: relief not corrected)",
                         dz_takeoff_plane=None if z_to is None else round(float((z_to - planes.plane_z).median()), 2),
                         plane_tilt_deg=float(planes.tilt_deg.median()), plane_rms_m=float(planes.rms_m.median()))
        lab, zopen = make_labels(fs.reset_index(drop=True), tops, z_takeoff=z_to)
        lab.to_csv(d / "labels.csv", index=False)
        pd.DataFrame(dict(frame=fs.frame.values, H_m=np.asarray(H_cam), scale_source="baro_only")).to_csv(d / "altitude_by_frame.csv", index=False)
        if terrain:
            lt = label_terrain(lab, tops, planes)
            lt.to_csv(d / "label_terrain.csv", index=False)
            extra["r_rms_m"] = round(float(np.sqrt(np.mean(lt.r_m ** 2))), 2) if len(lt) else None
        crop_sheets(d / "frames", lab, d)
        summary[s] = dict(n_frames=len(fs), H=float(fs.H.median()), n_tops=len(tops), n_tops_excluded=n_all - len(tops), n_labels=len(lab), z_open=zopen,
                          by_class=pd.cut(lab.height_m, [3, 10, 15, 20, 25, 99]).value_counts().sort_index().astype(int).tolist(),
                          above_half_H=int((lab.height_m > fs.H.median() / 2).sum()), **extra)
        print(s, summary[s], flush=True)
    json.dump(summary, open(out / "prepare_summary.json", "w"), indent=1)
    return summary


# ----------------------------------------------------------------------------- models and metrics
def _run(args, log: Path):
    with open(log, "w") as fh:
        subprocess.run([sys.executable, *args], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=True)


def tree_metrics(t2r_pairs: pd.DataFrame, mix_pairs: pd.DataFrame, visual: pd.DataFrame | None = None, seed=0) -> dict:
    rng = np.random.default_rng(seed); rm = lambda e: float(np.sqrt(np.mean(np.square(e))))
    P = t2r_pairs[["instance", "tree_id", "height_m", "height_pred_m", "h_stereo", "h_app"]].merge(
        mix_pairs[["instance", "height_pred_m"]].rename(columns={"height_pred_m": "mix"}), on="instance")
    w = np.clip((P.height_pred_m - 15) / 5, 0, 1); P["K2"] = (1 - w) * P.height_pred_m + w * P["mix"]
    T = P.groupby("tree_id").agg(h=("height_m", "first"), K2=("K2", "mean"), T2R=("height_pred_m", "mean"), MIX=("mix", "mean"),
                                 S=("h_stereo", "mean"), APP=("h_app", "mean")).reset_index()
    if visual is not None:
        T = T.merge(visual, on="tree_id", how="left")
    def block(t):
        o = dict(n=len(t), ref_mean=round(float(t.h.mean()), 2), rmse_const=round(rm(t.h - t.h.mean()), 2))
        for m in ["K2", "T2R", "MIX", "S", "APP"]:
            e = (t[m] - t.h).values; bs = [rm(e[rng.integers(0, len(e), len(e))]) for _ in range(2000)]
            o[m] = dict(rmse=round(rm(e), 2), ci=[round(float(v), 2) for v in np.percentile(bs, [2.5, 97.5])],
                        mae=round(float(np.mean(abs(e))), 2), bias=round(float(e.mean()), 2),
                        r=round(float(np.corrcoef(t[m], t.h)[0, 1]), 2) if len(t) > 2 else None)
        return o
    res = {"all": block(T)}
    if visual is not None:
        res["crown"] = block(T[T.visual == "crown"]); res["crown+edge"] = block(T[T.visual != "empty"])
    for lo, hi in [(3, 10), (10, 15), (15, 20), (20, 25), (25, 99)]:
        c = T[(T.h > lo) & (T.h <= hi)]
        if len(c) > 2:
            res[f"class {lo}-{hi}"] = {m: dict(n=len(c), rmse=round(rm(c[m] - c.h), 2), bias=round(float((c[m] - c.h).mean()), 2)) for m in ["K2", "S", "APP"]}
    return res, T


def evaluate(out: Path):
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        if (d / "metrics.json").exists():
            raise FileExistsError(f"{d / 'metrics.json'} exists")
        _run(["-m", "treeheight", "build-drone-dataset", "--frames", str(d / "frames"), "--labels", str(d / "labels.csv"), "--out", str(d / "ds_gsd010"),
              "--target-gsd", "0.10", "--align", "ground", "--pair-steps", "1", "2", "--altitude-by-frame", str(d / "altitude_by_frame.csv"), "--allow-baro"], d / "build.log")
        if "saved 0 instances" in (d / "build.log").read_text(errors="ignore"):  # no pair kept its ground plane (closed canopy)
            json.dump({"all": {"n": 0, "reason": "no pair with a ground plane (build.log)"}}, open(d / "metrics.json", "w"), indent=1)
            print(d.name, "no instances", flush=True)
            continue
        for tag, ck in (("t2r", T2R), ("mix", MIX)):
            _run(["-m", "treeheight", "evaluate-drone", "--checkpoint", ck, "--data", str(d / "ds_gsd010"), "--split", "test", "--z0-mode", "zero",
                  "--out", str(d / f"eval_{tag}")], d / f"eval_{tag}.log")
        vis = None
        if (out / "visual_check.csv").exists() or (d / "visual_check.csv").exists():
            v = pd.read_csv(d / "visual_check.csv" if (d / "visual_check.csv").exists() else out / "visual_check.csv")
            lab = pd.read_csv(d / "labels.csv").reset_index(drop=True); lab["crop_idx"] = lab.index
            vis = lab.merge(v[["crop_idx", "visual"]], on="crop_idx")[["tree_id", "visual"]]
        res, T = tree_metrics(pd.read_csv(d / "eval_t2r/test_pair_predictions.csv"), pd.read_csv(d / "eval_mix/test_pair_predictions.csv"), vis)
        p = pd.read_csv(d / "ds_gsd010/pairs.csv"); ok = p[p.skip_reason.isna() & (p.baseline_gps_m > 2)]
        res["scale_check_gps_over_homography"] = round(float((ok.baseline_gps_m / ok.baseline_m).median()), 3) if len(ok) else None
        T.to_csv(d / "trees_all_models.csv", index=False); json.dump(res, open(d / "metrics.json", "w"), indent=1)
        print(d.name, json.dumps(res["all"]["K2"]), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--frames", required=True); p.add_argument("--las", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--exclude-labelled", nargs="*", default=[], help="series folders of earlier flights: their labelled tops (and tops within 3 m) are left out")
    e = sub.add_parser("evaluate"); e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        return prepare(Path(a.frames), a.las, Path(a.out), a.exclude_labelled)
    return evaluate(Path(a.out))


if __name__ == "__main__":
    main()
