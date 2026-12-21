"""Reference heights of the author's own UAV trees from the national airborne lidar of LĢIA - D2 of the brief 25.09, section 3
of the UAV protocol accepted on 26.09 (docs/drafts/D4_uav_protocol_draft_2026-09-25.md; specification in journal 416).

1. A 1 m canopy height model from the classified LAS/LAZ points (DSM = highest return in a cell, noise classes 7 and 18
   left out; DTM = lowest ground point, class 2, gaps filled from the nearest ground cell; CHM = DSM - DTM >= 0), or from
   the LĢIA DSM/DTM rasters.  The year of the scan comes from the GPS time of the points (adjusted standard GPS time),
   else from the header date - rule R-A of D4 depends on it (2022 or later -> lidar is the primary reference).
2. The clicked top of a tree on a frame with a known pose (poses.json of ``drone-scale``) gives a ray; its first
   intersection with the DSM is the top on the map (a projection on the ground would miss it by r h / (H - h)).
3. The crown box of the click is projected onto the map at the height of the top; the reference is the 99th percentile of
   the CHM inside it (the NEON label rule, section 3.4), the maximum is a variant, and the NEON flags are computed:
   taller neighbour (max CHM in a 2 m ring - reference > 3 m) and hole in the box (reference < 0.5 x max of the ring).
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NOISE_CLASSES = (7, 18)
GROUND_CLASS = 2
GPS_EPOCH = dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc)
RING_M = 2.0
DEFAULT_HALF_BOX_PX = 40


@dataclass
class Rasters:
    dsm: np.ndarray
    dtm: np.ndarray
    chm: np.ndarray
    x0: float           # map x of the left edge
    y0: float           # map y of the top edge
    res: float
    crs: str | None = None
    scan_year: int | None = None
    year_source: str = ""
    n_points: int = 0

    @property
    def transform(self):
        from rasterio.transform import from_origin

        return from_origin(self.x0, self.y0, self.res, self.res)

    def sample(self, name: str, xs, ys) -> np.ndarray:
        """Bilinear sample of dsm / dtm / chm at map coordinates; NaN outside."""
        a = getattr(self, name)
        c = (np.asarray(xs, np.float64) - self.x0) / self.res - 0.5
        r = (self.y0 - np.asarray(ys, np.float64)) / self.res - 0.5
        c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
        u, v = c - c0, r - r0
        out = np.full(np.shape(c), np.nan)
        ok = (c0 >= 0) & (r0 >= 0) & (c0 + 1 < a.shape[1]) & (r0 + 1 < a.shape[0])
        cc, rr, uu, vv = c0[ok], r0[ok], u[ok], v[ok]
        out[ok] = a[rr, cc] * (1 - uu) * (1 - vv) + a[rr, cc + 1] * uu * (1 - vv) + a[rr + 1, cc] * (1 - uu) * vv + a[rr + 1, cc + 1] * uu * vv
        return out

    def save(self, out_dir: str | Path) -> None:
        import rasterio

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("dsm", "dtm", "chm"):
            a = getattr(self, name).astype(np.float32)
            with rasterio.open(out_dir / f"{name}.tif", "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="float32",
                               crs=self.crs, transform=self.transform, nodata=np.nan) as dst:
                dst.write(a, 1)
        (out_dir / "lidar_meta.json").write_text(json.dumps({"crs": self.crs, "scan_year": self.scan_year, "year_source": self.year_source,
                                                            "n_points": self.n_points, "res_m": self.res, "x0": self.x0, "y0": self.y0,
                                                            "shape": list(self.chm.shape)}, indent=2), encoding="utf-8")


def gps_time_to_datetime(t: float, adjusted: bool) -> dt.datetime | None:
    """LAS GPS time -> UTC datetime (leap seconds ignored); only adjusted standard GPS time carries the date.  Global
    encoding bit 0 should flag it, but some writers leave the bit clear: a value outside one week [0, 604800) cannot be
    GPS week time and is read as adjusted (journal 612: the LĢIA tiles, bit 0 = 0, times ~3.67e8 s = 6 May 2023)."""
    if not np.isfinite(t) or (not adjusted and 0.0 <= t < 604800.0):
        return None
    return GPS_EPOCH + dt.timedelta(seconds=float(t) + 1e9)


def _grid(xs, ys, res, bounds=None):
    if bounds is None:
        bounds = (np.floor(xs.min()), np.floor(ys.min()), np.ceil(xs.max()), np.ceil(ys.max()))
    x_min, y_min, x_max, y_max = bounds
    nx, ny = int(np.ceil((x_max - x_min) / res)), int(np.ceil((y_max - y_min) / res))
    col = np.floor((xs - x_min) / res).astype(int)
    row = np.floor((y_max - ys) / res).astype(int)
    ok = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
    return (x_min, y_max, nx, ny), col, row, ok


def _fill_nearest(a: np.ndarray) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    miss = ~np.isfinite(a)
    if not miss.any() or miss.all():
        return a
    idx = distance_transform_edt(miss, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def rasters_from_points(x, y, z, cls, res: float = 1.0, bounds=None, crs: str | None = None, scan_year=None, year_source="") -> Rasters:
    x, y, z, cls = (np.asarray(v) for v in (x, y, z, cls))
    keep = ~np.isin(cls, NOISE_CLASSES)
    x, y, z, cls = x[keep], y[keep], z[keep], cls[keep]
    (x0, y0, nx, ny), col, row, ok = _grid(x, y, res, bounds)
    dsm = np.full((ny, nx), -np.inf)
    np.maximum.at(dsm, (row[ok], col[ok]), z[ok])
    dsm[~np.isfinite(dsm)] = np.nan
    g = ok & (cls == GROUND_CLASS)
    dtm = np.full((ny, nx), np.inf)
    np.minimum.at(dtm, (row[g], col[g]), z[g])
    dtm[~np.isfinite(dtm)] = np.nan
    dtm = _fill_nearest(dtm)
    dsm = np.where(np.isfinite(dsm), dsm, dtm)
    chm = np.clip(dsm - dtm, 0.0, None)
    return Rasters(dsm, dtm, chm, float(x0), float(y0), float(res), crs, scan_year, year_source, int(ok.sum()))


def rasters_from_las(paths, res: float = 1.0, bounds=None, crs: str | None = None) -> Rasters:
    """Classified LAS/LAZ tiles of LĢIA -> 1 m DSM, DTM, CHM; the scan year from the median adjusted GPS time."""
    import laspy

    xs, ys, zs, cs, times, dates, adjusted = [], [], [], [], [], [], True
    for p in paths:
        las = laspy.read(str(p))
        xs.append(np.asarray(las.x))
        ys.append(np.asarray(las.y))
        zs.append(np.asarray(las.z))
        cs.append(np.asarray(las.classification))
        adj = bool(int(las.header.global_encoding.value) & 1) if hasattr(las.header.global_encoding, "value") else bool(int(las.header.global_encoding) & 1)
        adjusted = adjusted and adj
        if "gps_time" in las.point_format.dimension_names:
            times.append(np.asarray(las.gps_time))
        if las.header.creation_date is not None:
            dates.append(las.header.creation_date)
        if crs is None:
            try:
                c = las.header.parse_crs()
                crs = c.to_wkt() if c is not None else None
            except Exception:  # noqa: BLE001 - the CRS is then given by the caller or left empty
                pass
    year, source = None, "unknown"
    if times:
        t = np.concatenate(times)
        when = gps_time_to_datetime(float(np.median(t)), adjusted)
        if when is not None:
            year, source = when.year, "gps_time"
    if year is None and dates:
        # the header date is the day the FILE was written (LAS spec), e.g. a later re-delivery - not the flight; the
        # year is then unknown and comes from the caller (journal 609: the LĢIA 2022 tiles read as 2026 here)
        source = f"unknown (file created {max(d.year for d in dates)})"
    return rasters_from_points(np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(cs), res, bounds, crs, year, source)


def rasters_from_geotiffs(dsm_path, dtm_path, scan_year: int | None = None) -> Rasters:
    """The LĢIA DSM and DTM rasters (same grid) -> Rasters; the scan year must then be given."""
    import rasterio

    with rasterio.open(dsm_path) as a, rasterio.open(dtm_path) as b:
        if a.transform != b.transform or a.shape != b.shape:
            raise ValueError("DSM and DTM must share the grid")
        dsm, dtm = a.read(1).astype(np.float64), b.read(1).astype(np.float64)
        for arr, src in ((dsm, a), (dtm, b)):
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
        tr, crs = a.transform, a.crs.to_wkt() if a.crs else None
    dtm = _fill_nearest(dtm)
    dsm = np.where(np.isfinite(dsm), dsm, dtm)
    return Rasters(dsm, dtm, np.clip(dsm - dtm, 0.0, None), float(tr.c), float(tr.f), float(tr.a), crs, scan_year,
                   "given" if scan_year else "unknown")


# ----------------------------------------------------------------------------- reference heights
NEAR_MISS_M = 2.0  # a ray that passes the lidar surface closer than this before its first hit grazes an under-sampled top


def ray_dsm_hit(c: np.ndarray, d: np.ndarray, rasters: Rasters, step_m: float = 0.1, max_m: float = 400.0,
                near_miss_m: float = NEAR_MISS_M) -> tuple[np.ndarray | None, str]:
    """Top of the clicked crown on the map: the first point where the ray C + s d (d pointing down) meets the DSM, unless
    the ray passes the surface closer than ``near_miss_m`` before that - lidar at 4-6 points/m2 under-samples conifer tops,
    so a ray through the true top can pass just above the lidar crown and land on the ground behind it; the closest
    approach is then the top ("near_miss").  Returns (point, "hit" | "near_miss") or (None, "")."""
    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    s = np.arange(0.0, max_m, step_m)
    p = c[None, :] + s[:, None] * d[None, :]
    surf = rasters.sample("dsm", p[:, 0], p[:, 1])
    gap = p[:, 2] - surf
    below = np.isfinite(gap) & (gap <= 0)
    if not below.any():
        return None, ""
    i = int(np.argmax(below))
    g = np.where(np.isfinite(gap[:i]), gap[:i], np.inf)
    for j in np.flatnonzero(g < near_miss_m):
        # a pass over a crown: a local minimum of the clearance after which the ray rises above the surface again by
        # at least 0.5 m before its hit (the approach to the hit itself only keeps falling)
        if (j == 0 or g[j] <= g[j - 1]) and j + 1 < len(g) and g[j] <= g[j + 1] and np.max(g[j + 1:]) - g[j] >= 0.5:
            return np.array([p[j, 0], p[j, 1], surf[j]]), "near_miss"
    if i == 0:
        return p[0], "hit"
    a0, a1 = gap[i - 1], gap[i]
    w = a0 / (a0 - a1) if np.isfinite(a0) and a0 != a1 else 1.0
    return p[i - 1] + w * (p[i] - p[i - 1]), "hit"


def _box_polygon_on_map(corners_px: np.ndarray, rot: np.ndarray, c: np.ndarray, k_inv: np.ndarray, z: float) -> np.ndarray:
    rays = (np.c_[corners_px, np.ones(len(corners_px))] @ k_inv.T) @ rot
    s = (z - c[2]) / rays[:, 2]
    return c[None, :2] + s[:, None] * rays[:, :2]


def _cells_in_polygon(poly: np.ndarray, rasters: Rasters, grow_m: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(inside, ring) boolean masks of the grid cells whose centre lies in the polygon / in the ring of ``grow_m``."""
    from matplotlib.path import Path as MplPath

    ny, nx = rasters.chm.shape
    x_min, x_max = poly[:, 0].min() - grow_m - rasters.res, poly[:, 0].max() + grow_m + rasters.res
    y_min, y_max = poly[:, 1].min() - grow_m - rasters.res, poly[:, 1].max() + grow_m + rasters.res
    c0 = max(0, int(np.floor((x_min - rasters.x0) / rasters.res)))
    c1 = min(nx, int(np.ceil((x_max - rasters.x0) / rasters.res)) + 1)
    r0 = max(0, int(np.floor((rasters.y0 - y_max) / rasters.res)))
    r1 = min(ny, int(np.ceil((rasters.y0 - y_min) / rasters.res)) + 1)
    cols, rows = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    xc = rasters.x0 + (cols + 0.5) * rasters.res
    yc = rasters.y0 - (rows + 0.5) * rasters.res
    pts = np.c_[xc.ravel(), yc.ravel()]
    path = MplPath(poly)
    inside = path.contains_points(pts)
    ring = np.zeros_like(inside)
    if grow_m > 0:
        from scipy.spatial import cKDTree

        edges = np.vstack([np.linspace(poly[i], poly[(i + 1) % len(poly)], 50) for i in range(len(poly))])
        dist = cKDTree(edges).query(pts)[0]
        ring = ~inside & (dist <= grow_m)
    full_in = np.zeros((ny, nx), bool)
    full_ring = np.zeros((ny, nx), bool)
    full_in[rows.ravel()[inside], cols.ravel()[inside]] = True
    full_ring[rows.ravel()[ring], cols.ravel()[ring]] = True
    return full_in, full_ring


def tree_reference(labels: pd.DataFrame, poses: dict, camera_matrix, rasters: Rasters, undistort=None, half_box_px: int = DEFAULT_HALF_BOX_PX) -> pd.DataFrame:
    """Reference height of every labelled tree (one row per label row) whose frame has a pose."""
    k = np.asarray(camera_matrix, np.float64)
    k_inv = np.linalg.inv(k)
    rows = []
    for r in labels.itertuples():
        f = str(r.frame)
        row = {"frame": f, "tree_id": str(getattr(r, "tree_id", "") or ""), "x": float(r.x), "y": float(r.y)}
        pose = poses.get(f)
        if pose is None:
            rows.append({**row, "status": "no pose for the frame"})
            continue
        rot = np.asarray(pose["R_world_to_camera"], np.float64)
        c = np.asarray(pose["C_map"], np.float64)
        click = np.array([[float(r.x), float(r.y)]])
        has_box = all(hasattr(r, a) and pd.notna(getattr(r, a)) for a in ("x0", "y0", "x1", "y1"))
        if has_box:
            box = np.array([[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1], [r.x0, r.y1]], np.float64)
        else:
            box = click + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half_box_px
        if undistort is not None:
            click, box = np.asarray(undistort(click)), np.asarray(undistort(box))
        ray = (np.r_[click[0], 1.0] @ k_inv.T) @ rot
        top, top_kind = ray_dsm_hit(c, ray, rasters)
        if top is None:
            rows.append({**row, "status": "ray does not meet the DSM"})
            continue
        poly = _box_polygon_on_map(box, rot, c, k_inv, float(top[2]))
        inside, ring = _cells_in_polygon(poly, rasters, RING_M)
        vals = rasters.chm[inside]
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            rows.append({**row, "status": "box covers no CHM cell"})
            continue
        ref = float(np.percentile(vals, 99))
        ring_v = rasters.chm[ring]
        ring_max = float(np.nanmax(ring_v)) if np.isfinite(ring_v).any() else float("nan")
        rows.append({**row, "status": "ok", "ref_lgia_m": ref, "max_lgia_m": float(vals.max()), "top_x": float(top[0]), "top_y": float(top[1]),
                     "top_z": float(top[2]), "top_kind": top_kind, "chm_at_top_m": float(rasters.sample("chm", [top[0]], [top[1]])[0]), "box_area_m2": float(inside.sum() * rasters.res ** 2),
                     "ring_max_m": ring_max, "taller_neighbour": bool(np.isfinite(ring_max) and ring_max - ref > 3.0),
                     "hole_in_box": bool(np.isfinite(ring_max) and ref < 0.5 * ring_max), "box_source": "labels" if has_box else f"square {half_box_px} px",
                     "ref_source": "lidar_lgia", "scan_year": rasters.scan_year, "year_source": rasters.year_source})
    return pd.DataFrame(rows)


def lgia_reference(labels_csv, poses_json, out_dir, las=None, dsm=None, dtm=None, scan_year: int | None = None, camera=None,
                   res: float = 1.0, crs: str | None = None, log=print) -> pd.DataFrame:
    """The ``lgia-reference`` command -> <out>/ref_heights.csv, dsm/dtm/chm.tif, lidar_meta.json, run_meta.json."""
    from ..inference.drone import CameraCalibration

    out_dir = Path(out_dir)
    if (out_dir / "ref_heights.csv").exists():
        raise FileExistsError(f"{out_dir / 'ref_heights.csv'} exists: choose a new folder (nothing is overwritten)")
    labels = pd.read_csv(labels_csv)
    pj = json.loads(Path(poses_json).read_text(encoding="utf-8"))
    calib = CameraCalibration.load(camera) if isinstance(camera, (str, Path)) else camera
    k = calib.matrix if calib is not None else np.asarray(pj["camera_matrix"], np.float64)
    if las:
        rasters = rasters_from_las(las, res=res, crs=crs)
    elif dsm and dtm:
        rasters = rasters_from_geotiffs(dsm, dtm, scan_year)
    else:
        raise ValueError("give --las files or --dsm with --dtm")
    if scan_year is not None and rasters.year_source != "gps_time":
        rasters.scan_year, rasters.year_source = int(scan_year), "given"
    ref = tree_reference(labels, pj["poses"], k, rasters, calib.undistort_points if calib is not None else None)
    out_dir.mkdir(parents=True, exist_ok=True)
    rasters.save(out_dir)
    ref.to_csv(out_dir / "ref_heights.csv", index=False)
    try:
        from ..utils.provenance import write_run_meta

        write_run_meta(out_dir, extra={"kind": "lgia_reference", "labels": str(labels_csv), "poses": str(poses_json), "las": [str(p) for p in (las or [])],
                                       "dsm": str(dsm) if dsm else None, "dtm": str(dtm) if dtm else None, "scan_year": rasters.scan_year,
                                       "year_source": rasters.year_source, "n_labels": int(len(labels)),
                                       "n_ok": int((ref.get("status", pd.Series(dtype=str)) == "ok").sum())})
    except Exception:  # noqa: BLE001
        pass
    rule = "primary (R-A: scan 2022 or later)" if (rasters.scan_year or 0) >= 2022 else "descriptive (R-A: scan before 2022 or unknown)"
    log(f"LĢIA scan year {rasters.scan_year} ({rasters.year_source}) -> lidar reference is {rule}; "
        f"{int((ref.get('status', pd.Series(dtype=str)) == 'ok').sum())}/{len(ref)} trees with a reference")
    return ref
