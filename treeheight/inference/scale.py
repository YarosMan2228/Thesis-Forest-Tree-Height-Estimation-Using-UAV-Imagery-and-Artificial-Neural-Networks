"""Metric scale (flight height H) and camera pose of gimbal-less UAV frames without ground markers - D1 of the brief 25.09,
implementing section 2 of the UAV protocol accepted by the author on 26.09 (docs/drafts/D4_uav_protocol_draft_2026-09-25.md,
journal 407; specification in journals 412 and 416).

S1, orthophoto anchor (primary, zero-shot): >= 8 ground control points picked in QGIS Georeferencer on an anchor frame
(``<frame>.points``: map X/Y of the orthophoto, pixel of the frame), ground elevation from a DTM, pinhole K and distortion
from the chessboard calibration -> perspective-n-point pose -> H = distance from the camera to the plane fitted to the
control points.  Acceptance: >= 6 points after dropping outliers (ground residual > max(3 medians, 0.1 m)), RMS ground
residual <= 1.0 m, leave-one-out spread of H <= 4 % (D4 had 0.5 m and 2 %; changed on the synthetic check of D3 before any
real data, with the author's consent on 27.09 - journals 419, 420).

S2, tape (zero-shot, fall-back and check): two ground objects a taped distance L apart clicked in a frame; their rays meet
the ground plane n.X = H at X_i = H r_i / (n.r_i), so  H = L / || r_1/(n.r_1) - r_2/(n.r_2) ||  (f L / l for a nadir frame).

Transfer along a series: consecutive frames are related by their ground homography, decomposed with K into X_B = R X_A + t
(t in units of the distance of A to the ground plane, normal n):  d_B / d_A = 1 + (R n).t.  H is carried from every known
frame forward and backward; between two known frames the carried value must meet the second within 3 % (closure), else the
frames between them get no H; poses are carried the same way (C_B = C_A - R_B^T t d_A) for the LiDAR reference of D2.

Choice (D4): S1 where an anchor is accepted, else S2; a series with neither is not numeric (``baro_only``).  S3, the
barometric height of flight_log.csv, is never used as H for a numeric result - it only flags a series when it differs from
the chosen H by more than 10 %; S1 and S2 on the same frame are flagged when they differ by more than 3 %.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

BARO_TOL = 0.10          # D4 section 2: S3 differs from S1/S2 by more than 10 % -> flag
S1_S2_TOL = 0.03         # S1 and S2 on the same frame differ by more than 3 % -> flag
CLOSURE_TOL = 0.03       # transferred H must meet the next known frame within 3 %
ANCHOR_MIN_POINTS = 6
ANCHOR_MAX_RMS_M = 1.0          # D4 had 0.5 m; changed before any real data on the synthetic check (journals 419-420, author 27.09)
ANCHOR_MAX_LOO_SPREAD = 0.04    # D4 had 2 %; same change
OUTLIER_K = 3.0
OUTLIER_FLOOR_M = 0.1           # a point with a ground residual <= 0.1 m is never an outlier (journal 420)
NADIR = np.array([0.0, 0.0, 1.0])
TAPE_COLUMNS = ("frame", "x1", "y1", "x2", "y2", "length_m")
LOG_COLUMNS = ("series", "first_frame", "last_frame", "baro_m")
NUMERIC_SOURCES = ("s1", "s1_transfer", "s2", "s2_transfer")


# ----------------------------------------------------------------------------- S2: tape
def height_from_tape(p1, p2, length_m: float, camera_matrix, normal=None) -> float:
    """Flight height H [m] from two clicked ground points ``p1``, ``p2`` (pixels of the undistorted frame) a taped
    ``length_m`` apart; ``normal`` = unit normal of the ground plane in camera coordinates (None = nadir)."""
    if not (np.isfinite(length_m) and length_m > 0):
        raise ValueError("the taped length must be a positive number of metres")
    k_inv = np.linalg.inv(np.asarray(camera_matrix, np.float64))
    n = NADIR if normal is None else np.asarray(normal, np.float64)
    n = n / np.linalg.norm(n)
    if n[2] < 0:
        n = -n  # the ground lies in front of the camera
    rays = np.c_[np.asarray([p1, p2], np.float64).reshape(2, 2), np.ones(2)] @ k_inv.T
    s = rays @ n
    if np.any(s <= 0):
        raise ValueError("a click ray does not meet the ground plane in front of the camera")
    x = rays / s[:, None]  # the two points on the plane at unit distance
    span = float(np.linalg.norm(x[0] - x[1]))
    if span <= 0:
        raise ValueError("the two clicks coincide")
    return float(length_m) / span


# ----------------------------------------------------------------------------- pair motion (transfer)
@dataclass
class PlaneMotion:
    """X_B = R X_A + t d_A (camera coordinates, OpenCV), ground plane n.X_A = d_A; ratio = d_B / d_A."""
    R: np.ndarray
    t: np.ndarray
    n: np.ndarray
    ratio: float
    tilt_deg: float
    n_inliers: int = 0


def plane_motion_from_homography(hm, camera_matrix, pts_a) -> PlaneMotion:
    from .drone import decompose_ground_homography

    rot, t, n = decompose_ground_homography(np.asarray(hm, np.float64), np.asarray(camera_matrix, np.float64), np.asarray(pts_a, np.float64))
    rot, t, n = np.asarray(rot, np.float64), np.asarray(t, np.float64).ravel(), np.asarray(n, np.float64).ravel()
    ratio = float(1.0 + (rot @ n) @ t)
    tilt = float(np.degrees(np.arccos(np.clip(abs(n[2]) / np.linalg.norm(n), -1.0, 1.0))))
    return PlaneMotion(R=rot, t=t, n=n / np.linalg.norm(n), ratio=ratio, tilt_deg=tilt)


def plane_motion_from_matches(matches: pd.DataFrame, camera_matrix) -> PlaneMotion:
    """Ground homography of matched points (xa, ya, xb, yb in undistorted pixels) -> plane motion A -> B."""
    from .drone import ground_homography

    hm, inl = ground_homography(matches)
    m = plane_motion_from_homography(hm, camera_matrix, matches[["xa", "ya"]].to_numpy(np.float64)[inl])
    m.n_inliers = int(np.sum(inl))
    return m


def plane_motion_from_images(img_a: np.ndarray, img_b: np.ndarray, camera_matrix) -> PlaneMotion:
    from .drone import sift_matches

    return plane_motion_from_matches(sift_matches(img_a, img_b), camera_matrix)


def normal_from_pair(img_a: np.ndarray, img_b: np.ndarray, camera_matrix) -> tuple[np.ndarray, float]:
    """Ground-plane normal of frame A (camera coordinates) and its tilt from the optical axis [deg]."""
    m = plane_motion_from_images(img_a, img_b, camera_matrix)
    n = m.n if m.n[2] > 0 else -m.n
    return n, m.tilt_deg


# ----------------------------------------------------------------------------- S1: orthophoto anchor
def read_points(path: str | Path) -> pd.DataFrame:
    """QGIS Georeferencer ``.points`` -> map_x, map_y, px, py (pixel column/row of the frame), enabled.
    QGIS 3 writes ``mapX,mapY,sourceX,sourceY,enable,dX,dY,residual`` after a ``#CRS: …`` line, with sourceY negative
    (raster y axis points down); QGIS 2 writes ``mapX,mapY,pixelX,pixelY,enable`` with positive rows."""
    lines = [ln for ln in Path(path).read_text(encoding="utf-8-sig").splitlines() if ln.strip() and not ln.startswith("#")]
    from io import StringIO

    d = pd.read_csv(StringIO("\n".join(lines)))
    cols = {c.lower(): c for c in d.columns}
    xk = cols.get("sourcex") or cols.get("pixelx")
    yk = cols.get("sourcey") or cols.get("pixely")
    if not (xk and yk and "mapx" in cols and "mapy" in cols):
        raise ValueError(f"{path}: not a QGIS .points file (columns {list(d.columns)})")
    py = d[yk].astype(float)
    if (py < 0).mean() > 0.5:
        py = -py
    out = pd.DataFrame({"map_x": d[cols["mapx"]].astype(float), "map_y": d[cols["mapy"]].astype(float),
                        "px": d[xk].astype(float), "py": py,
                        "enabled": d[cols["enable"]].astype(int).astype(bool) if "enable" in cols else True})
    return out[out.enabled].reset_index(drop=True)


def sample_dtm(dtm_path: str | Path, xs, ys) -> np.ndarray:
    """Bilinear DTM elevation at map coordinates (same CRS as the raster); NaN outside or on nodata."""
    import rasterio

    xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    with rasterio.open(dtm_path) as src:
        a = src.read(1).astype(np.float64)
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
        inv = ~src.transform
        cols, rows = inv * (xs, ys)
    c0, r0 = np.floor(np.asarray(cols) - 0.5).astype(int), np.floor(np.asarray(rows) - 0.5).astype(int)
    fc, fr = np.asarray(cols) - 0.5 - c0, np.asarray(rows) - 0.5 - r0
    out = np.full(len(xs), np.nan)
    ok = (c0 >= 0) & (r0 >= 0) & (c0 + 1 < a.shape[1]) & (r0 + 1 < a.shape[0])
    c, r, u, v = c0[ok], r0[ok], fc[ok], fr[ok]
    out[ok] = (a[r, c] * (1 - u) * (1 - v) + a[r, c + 1] * u * (1 - v) + a[r + 1, c] * (1 - u) * v + a[r + 1, c + 1] * u * v)
    return out


def _fit_plane(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares plane through 3-D points: (point, unit normal pointing up)."""
    p0 = p.mean(0)
    _, _, vt = np.linalg.svd(p - p0)
    n = vt[-1]
    return p0, (n if n[2] > 0 else -n)


def _pnp(obj: np.ndarray, img: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World->camera rotation and camera centre from >= 4 correspondences (undistorted pixels, zero distortion)."""
    import cv2

    ok, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), img.astype(np.float64), k, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj.astype(np.float64), img.astype(np.float64), k, None, rvec, tvec)
    rot = cv2.Rodrigues(rvec)[0]
    return rot, (-rot.T @ tvec).ravel()


def _ground_residuals(obj: np.ndarray, img: np.ndarray, k: np.ndarray, rot: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Horizontal distance [m] between each control point and the intersection of its pixel ray with the horizontal
    plane at the point's own elevation."""
    rays = (np.c_[img, np.ones(len(img))] @ np.linalg.inv(k).T) @ rot  # world directions, rows = R^T K^-1 p
    s = (obj[:, 2] - c[2]) / rays[:, 2]
    hit = c + s[:, None] * rays
    return np.hypot(hit[:, 0] - obj[:, 0], hit[:, 1] - obj[:, 1])


@dataclass
class AnchorResult:
    frame: str
    accepted: bool
    H_m: float
    n_points: int
    n_used: int
    rms_ground_m: float
    loo_spread: float
    tilt_deg: float
    R: np.ndarray = field(repr=False)          # world -> camera (OpenCV camera: x right, y down, z forward)
    C: np.ndarray = field(repr=False)          # camera centre, map coordinates
    reasons: list = field(default_factory=list)

    def row(self) -> dict:
        return {"frame": self.frame, "s1_accepted": self.accepted, "H_s1_m": self.H_m, "s1_n_points": self.n_points, "s1_n_used": self.n_used,
                "s1_rms_ground_m": self.rms_ground_m, "s1_loo_spread": self.loo_spread, "s1_tilt_deg": self.tilt_deg,
                "s1_reasons": "; ".join(self.reasons)}


def anchor_from_points(frame: str, points: pd.DataFrame, ground_z, camera_matrix, undistort=None) -> AnchorResult:
    """S1 anchor of one frame.  ``points``: map_x, map_y, px, py; ``ground_z``: elevations of the points (array) or one
    number; ``undistort``: callable (N,2) -> (N,2) of the camera calibration (None = the pixels are already undistorted)."""
    k = np.asarray(camera_matrix, np.float64)
    z = np.broadcast_to(np.asarray(ground_z, np.float64), (len(points),)).copy()
    ok = np.isfinite(z)
    pts = points[ok].reset_index(drop=True)
    z = z[ok]
    img = pts[["px", "py"]].to_numpy(np.float64)
    if undistort is not None:
        img = np.asarray(undistort(img), np.float64)
    obj = np.c_[pts.map_x.to_numpy(np.float64), pts.map_y.to_numpy(np.float64), z]
    origin = obj.mean(0)
    obj_l = obj - origin
    reasons = []
    n_all = int(len(points))
    if len(obj_l) < 4:
        return AnchorResult(frame, False, float("nan"), n_all, int(len(obj_l)), float("nan"), float("nan"), float("nan"),
                            np.eye(3), np.full(3, np.nan), [f"only {len(obj_l)} points with a ground elevation"])
    use = np.ones(len(obj_l), bool)
    rot, c = _pnp(obj_l, img, k)
    res = _ground_residuals(obj_l, img, k, rot, c)
    med = float(np.median(res))
    if med > 0:
        use = res <= max(OUTLIER_K * med, OUTLIER_FLOOR_M)
        if use.sum() >= 4 and not use.all():
            rot, c = _pnp(obj_l[use], img[use], k)
            res = _ground_residuals(obj_l, img, k, rot, c)
    p0, n = _fit_plane(obj_l[use])
    h = float(abs(n @ (c - p0)))
    rms = float(np.sqrt(np.mean(res[use] ** 2)))
    loo = []
    idx = np.flatnonzero(use)
    if len(idx) >= 5:
        for i in idx:
            keep = use.copy()
            keep[i] = False
            r_i, c_i = _pnp(obj_l[keep], img[keep], k)
            p0_i, n_i = _fit_plane(obj_l[keep])
            loo.append(float(abs(n_i @ (c_i - p0_i))))
    spread = float((max(loo) - min(loo)) / h) if loo else float("nan")
    optical_axis = rot.T @ NADIR  # world direction of the camera z axis
    tilt = float(np.degrees(np.arccos(np.clip(-optical_axis @ n, -1.0, 1.0))))
    if use.sum() < ANCHOR_MIN_POINTS:
        reasons.append(f"{int(use.sum())} points after outliers < {ANCHOR_MIN_POINTS}")
    if not rms <= ANCHOR_MAX_RMS_M:
        reasons.append(f"RMS ground residual {rms:.2f} m > {ANCHOR_MAX_RMS_M}")
    if not (np.isfinite(spread) and spread <= ANCHOR_MAX_LOO_SPREAD):
        reasons.append(f"leave-one-out spread of H {spread:.3f} > {ANCHOR_MAX_LOO_SPREAD}")
    return AnchorResult(frame, not reasons, h, n_all, int(use.sum()), rms, spread, tilt, rot, c + origin, reasons)


# ----------------------------------------------------------------------------- series and transfer
def read_tape(path: str | Path) -> pd.DataFrame:
    t = pd.read_csv(path)
    missing = [c for c in TAPE_COLUMNS if c not in t.columns]
    if missing:
        raise ValueError(f"{path}: tape.csv needs the columns {list(TAPE_COLUMNS)}; missing {missing}")
    return t


def read_flight_log(path: str | Path) -> pd.DataFrame:
    log = pd.read_csv(path)
    missing = [c for c in LOG_COLUMNS if c not in log.columns]
    if missing:
        raise ValueError(f"{path}: flight_log.csv needs the columns {list(LOG_COLUMNS)}; missing {missing}")
    if log["series"].astype(str).duplicated().any():
        raise ValueError("flight_log.csv: a series name is repeated")
    return log


def series_of_frames(files: list[str], log: pd.DataFrame) -> dict[str, str]:
    """frame name -> series name, from the first/last frame of every series in the flight order of ``files``."""
    order = {f: i for i, f in enumerate(files)}
    out: dict[str, str] = {}
    for r in log.itertuples():
        for f in (r.first_frame, r.last_frame):
            if f not in order:
                raise ValueError(f"flight_log.csv: frame {f} of series {r.series} is not in the frame folder")
        i0, i1 = order[r.first_frame], order[r.last_frame]
        if i1 < i0:
            raise ValueError(f"flight_log.csv: series {r.series} ends before it starts")
        for f in files[i0:i1 + 1]:
            if f in out:
                raise ValueError(f"flight_log.csv: frame {f} belongs to two series ({out[f]}, {r.series})")
            out[f] = str(r.series)
    return out


def transfer_heights(n_frames: int, known: dict[int, float], ratios: list[float | None], tol: float = CLOSURE_TOL) -> list[dict]:
    """H along one series of ``n_frames`` consecutive frames.  ``known``: index -> H of the frames with their own
    estimate; ``ratios[i]`` = d_{i+1}/d_i of the pair (i, i+1), None where the pair could not be solved.  Returns per frame
    {"H": value or NaN, "kind": "known" | "transfer" | "none", "closure": relative misclosure of its stretch or NaN,
    "reason": text}."""
    out = [{"H": float("nan"), "kind": "none", "closure": float("nan"), "reason": ""} for _ in range(n_frames)]
    ks = sorted(known)
    for i in ks:
        out[i].update(H=float(known[i]), kind="known")
    if not ks:
        for o in out:
            o["reason"] = "no frame with its own scale"
        return out

    def carry(i0: int, step: int, stop: int) -> list[tuple[int, float]]:
        """H carried from frame i0 until ``stop`` (exclusive) in direction ``step``; stops at a broken pair."""
        h, res, i = float(known[i0]), [], i0
        while i + step != stop and 0 <= i + step < n_frames:
            r = ratios[i] if step > 0 else ratios[i - 1]
            if r is None or not np.isfinite(r) or r <= 0:
                break
            h = h * r if step > 0 else h / r
            i += step
            res.append((i, h))
        return res

    # stretches between consecutive known frames: carry forward, check closure, spread the misclosure geometrically
    for a, b in zip(ks[:-1], ks[1:]):
        if b - a == 1:
            continue
        fwd = carry(a, +1, b + 1)
        if len(fwd) != b - a:
            broken_at = a + len(fwd)
            for i in range(a + 1, b):
                if out[i]["kind"] == "none":
                    out[i]["reason"] = f"transfer chain broken at pair {broken_at}-{broken_at + 1}"
            # carry from both ends as far as the chain goes, without a closure check
            for i, h in fwd[:-1] if fwd and fwd[-1][0] == b else fwd:
                if i < b:
                    out[i].update(H=h, kind="transfer", reason="no closure (chain broken)")
            for i, h in carry(b, -1, a - 1):
                if i > a and out[i]["kind"] == "none":
                    out[i].update(H=h, kind="transfer", reason="no closure (chain broken)")
            continue
        h_end = fwd[-1][1]
        mis = h_end / float(known[b]) - 1.0
        if abs(mis) > tol:
            for i in range(a + 1, b):
                out[i].update(H=float("nan"), kind="none", closure=mis, reason=f"closure {mis:+.1%} > {tol:.0%}")
            continue
        m = b - a
        for j, (i, h) in enumerate(fwd[:-1], start=1):
            out[i].update(H=h / (1.0 + mis) ** (j / m), kind="transfer", closure=mis, reason="")
    # before the first and after the last known frame: one-sided transfer
    for i, h in carry(ks[0], -1, -1):
        out[i].update(H=h, kind="transfer", reason="no closure (one side)")
    for i, h in carry(ks[-1], +1, n_frames):
        out[i].update(H=h, kind="transfer", reason="no closure (one side)")
    for i in range(n_frames):
        if out[i]["kind"] == "none" and not out[i]["reason"]:
            out[i]["reason"] = "transfer chain broken"
    return out


def transfer_poses(n_frames: int, anchors: dict[int, tuple[np.ndarray, np.ndarray]], motions: list[PlaneMotion | None],
                   heights: list[float]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """World->camera rotation and centre of every frame reachable from an S1 anchor through solved pairs; the metric
    translation of a pair uses the plane distance d_A = H of frame A.  The nearest anchor wins."""
    poses: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    for a, (r_a, c_a) in anchors.items():
        poses[a] = (r_a, c_a, 0)
        r, c, i, dist = r_a, c_a, a, 0
        while i + 1 < n_frames and motions[i] is not None and np.isfinite(heights[i]):
            m = motions[i]
            r_b = m.R @ r
            c_b = c - r_b.T @ (m.t * heights[i])
            i, dist, r, c = i + 1, dist + 1, r_b, c_b
            if i not in poses or poses[i][2] > dist:
                poses[i] = (r, c, dist)
        r, c, i, dist = r_a, c_a, a, 0
        while i - 1 >= 0 and motions[i - 1] is not None and np.isfinite(heights[i]):
            m = motions[i - 1]
            d_a = heights[i] / m.ratio
            r_prev = m.R.T @ r
            c_prev = c + r.T @ (m.t * d_a)
            i, dist, r, c = i - 1, dist + 1, r_prev, c_prev
            if i not in poses or poses[i][2] > dist:
                poses[i] = (r, c, dist)
    return {i: (v[0], v[1]) for i, v in poses.items()}


def choose_heights(files: list[str], series: dict[str, str], s1: dict[str, AnchorResult], s2: dict[str, float],
                   motions: dict[str, PlaneMotion | None], baro: dict[str, float]) -> pd.DataFrame:
    """Per frame: H and its source by the rule of D4 section 2 (S1 accepted > S2 > not numeric), with the transfer along
    each series, the S1-S2 and barometer checks."""
    rows = []
    for s in dict.fromkeys(series[f] for f in files):
        fr = [f for f in files if series[f] == s]
        ratios = [motions[f].ratio if motions.get(f) is not None else None for f in fr[:-1]]
        s1_known = {i: s1[f].H_m for i, f in enumerate(fr) if f in s1 and s1[f].accepted}
        s2_known = {i: s2[f] for i, f in enumerate(fr) if f in s2}
        base, known = ("s1", s1_known) if s1_known else (("s2", s2_known) if s2_known else ("none", {}))
        res = transfer_heights(len(fr), known, ratios)
        b = baro.get(s, float("nan"))
        for i, f in enumerate(fr):
            r = res[i]
            if base == "none":
                src = "baro_only" if np.isfinite(b) and b > 0 else "none"
                h = float(b) if src == "baro_only" else float("nan")
                reason = "no accepted S1 anchor and no tape measurement in the series"
            else:
                src = {"known": base, "transfer": f"{base}_transfer"}.get(r["kind"], "none")
                h, reason = r["H"], r["reason"]
            row = {"frame": f, "series": s, "H_m": h, "scale_source": src, "numeric": src in NUMERIC_SOURCES and np.isfinite(h),
                   "closure": r["closure"], "reason": reason, "H_s2_m": s2.get(f, float("nan")), "H_baro_m": b}
            if f in s1:
                row.update(s1[f].row())
            if base == "s1" and f in s2 and np.isfinite(h):  # S2 checks the S1 (or S1-transferred) height of its frame
                row["s1_s2_diff"] = s2[f] / h - 1.0
                row["s1_s2_flag"] = bool(abs(row["s1_s2_diff"]) > S1_S2_TOL)
            ratio = h / b if (np.isfinite(h) and np.isfinite(b) and b > 0 and src != "baro_only") else float("nan")
            row["baro_ratio"] = ratio
            row["baro_flag"] = bool(np.isfinite(ratio) and abs(ratio - 1.0) > BARO_TOL)
            rows.append(row)
    return pd.DataFrame(rows)


def load_altitude_by_frame(path: str | Path, allow_baro: bool = False) -> dict[str, tuple[float, str]]:
    """altitude_by_frame.csv -> {frame: (H_m, scale_source)} of the frames usable for a numeric result (S1/S2 and their
    transfer); ``allow_baro`` adds the barometer-only frames for a descriptive dataset."""
    d = pd.read_csv(path)
    if "frame" not in d.columns or "H_m" not in d.columns:
        raise ValueError(f"{path}: needs the columns frame and H_m")
    src = d["scale_source"].astype(str) if "scale_source" in d.columns else pd.Series(["by_frame"] * len(d))
    out = {}
    for f, h, s in zip(d["frame"].astype(str), pd.to_numeric(d["H_m"], errors="coerce"), src):
        usable = s in NUMERIC_SOURCES or s == "by_frame" or (allow_baro and s == "baro_only")
        if usable and np.isfinite(h) and h > 0:
            out[f] = (float(h), str(s))
    return out


# ----------------------------------------------------------------------------- command
def drone_scale(frames_dir: str | Path, out_dir: str | Path, camera=None, tape_csv=None, flight_log_csv=None, points_dir=None,
                dtm=None, ground_z: float | None = None, focal_px: float | None = None, normal: str = "pair", log=print,
                motions_override: dict | None = None) -> pd.DataFrame:
    """The ``drone-scale`` command -> <out>/altitude_by_frame.csv, anchors.csv, tape_rows.csv, poses.json, run_meta.json.
    ``motions_override`` (tests): {frame: PlaneMotion or None} instead of solving the pairs from the images."""
    from .drone import CameraCalibration, load_rgb, read_drone_meta

    frames_dir, out_dir = Path(frames_dir), Path(out_dir)
    if (out_dir / "altitude_by_frame.csv").exists():
        raise FileExistsError(f"{out_dir / 'altitude_by_frame.csv'} exists: choose a new folder (nothing is overwritten)")
    files = sorted(p.name for p in frames_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        raise ValueError(f"no frames in {frames_dir}")
    calib = CameraCalibration.load(camera) if isinstance(camera, (str, Path)) else camera
    if calib is not None:
        k = calib.matrix
    else:
        if not focal_px:
            raise ValueError("pass camera.json or --focal-px")
        m0 = read_drone_meta(frames_dir / files[0])
        k = np.array([[focal_px, 0.0, (m0.width - 1) / 2.0], [0.0, focal_px, (m0.height - 1) / 2.0], [0.0, 0.0, 1.0]])
    und = calib.undistort_points if calib is not None else None
    if flight_log_csv is not None:
        flog = read_flight_log(flight_log_csv)
        series = series_of_frames(files, flog)
        outside = [f for f in files if f not in series]
        if outside:
            raise ValueError(f"{len(outside)} frame(s) outside every series of flight_log.csv, e.g. {outside[:3]}")
        baro = {str(r.series): float(r.baro_m) for r in flog.itertuples()}
    else:
        series, baro = {f: "all" for f in files}, {}
    images: dict[str, np.ndarray] = {}

    def img(name: str) -> np.ndarray:
        if name not in images:
            im = load_rgb(frames_dir / name)
            images[name] = calib.undistort_image(im) if calib is not None else im
        return images[name]

    # pair motions inside each series
    motions: dict[str, PlaneMotion | None] = {}
    for i, f in enumerate(files[:-1]):
        g = files[i + 1]
        if series[f] != series[g]:
            continue
        if motions_override is not None:
            motions[f] = motions_override.get(f)
            continue
        try:
            motions[f] = plane_motion_from_images(img(f), img(g), k)
        except Exception as e:  # noqa: BLE001 - a broken pair breaks the transfer chain, with the reason logged
            log(f"{f} -> {g}: ground plane not solved ({e})")
            motions[f] = None
    # S1 anchors
    s1: dict[str, AnchorResult] = {}
    pdir = Path(points_dir) if points_dir is not None else frames_dir
    for f in files:
        pf = pdir / f"{f}.points"
        if not pf.exists():
            pf = pdir / f"{Path(f).stem}.points"
        if not pf.exists():
            continue
        pts = read_points(pf)
        if dtm is not None:
            z = sample_dtm(dtm, pts.map_x, pts.map_y)
        elif ground_z is not None:
            z = float(ground_z)
        else:
            raise ValueError("S1 anchors need --dtm or --ground-z for the elevation of the control points")
        s1[f] = anchor_from_points(f, pts, z, k, und)
        a = s1[f]
        log(f"S1 {f}: H {a.H_m:.2f} m, {a.n_used}/{a.n_points} points, RMS {a.rms_ground_m:.2f} m, LOO {a.loo_spread:.3f} -> "
            + ("accepted" if a.accepted else "REJECTED: " + "; ".join(a.reasons)))
    # S2 tape
    s2: dict[str, float] = {}
    tape_rows = []
    if tape_csv is not None:
        tape = read_tape(tape_csv)
        for r in tape.itertuples():
            f = str(r.frame)
            if f not in series:
                raise ValueError(f"tape.csv: frame {f} is not in {frames_dir}")
            m = motions.get(f)
            n = None
            if normal == "pair" and m is not None:
                n = m.n if m.n[2] > 0 else -m.n
            pts = np.array([[r.x1, r.y1], [r.x2, r.y2]], np.float64)
            if und is not None:
                pts = und(pts)
            h = height_from_tape(pts[0], pts[1], float(r.length_m), k, n)
            tape_rows.append({"frame": f, "length_m": float(r.length_m), "H_tape_m": h,
                              "H_nadir_m": height_from_tape(pts[0], pts[1], float(r.length_m), k, None),
                              "normal_source": "pair_homography" if n is not None else "nadir_assumed",
                              "note": str(getattr(r, "note", ""))})
        tr = pd.DataFrame(tape_rows)
        s2 = {f: float(g.H_tape_m.median()) for f, g in tr.groupby("frame")}
    result = choose_heights(files, series, s1, s2, motions, baro)
    # poses from the S1 anchors (for the LiDAR reference of D2)
    poses_out = {}
    for s in dict.fromkeys(series[f] for f in files):
        fr = [f for f in files if series[f] == s]
        anchors = {i: (s1[f].R, s1[f].C) for i, f in enumerate(fr) if f in s1 and s1[f].accepted}
        if not anchors:
            continue
        hs = [float(result.set_index("frame").loc[f, "H_m"]) for f in fr]
        ps = transfer_poses(len(fr), anchors, [motions.get(f) for f in fr[:-1]], hs)
        for i, (rot, c) in ps.items():
            poses_out[fr[i]] = {"R_world_to_camera": rot.tolist(), "C_map": c.tolist(), "anchor": fr[i] in s1 and s1[fr[i]].accepted}
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "altitude_by_frame.csv", index=False)
    pd.DataFrame([a.row() for a in s1.values()]).to_csv(out_dir / "anchors.csv", index=False)
    pd.DataFrame(tape_rows).to_csv(out_dir / "tape_rows.csv", index=False)
    (out_dir / "poses.json").write_text(json.dumps({"camera_matrix": np.asarray(k).tolist(), "poses": poses_out}, indent=1), encoding="utf-8")
    try:
        from ..utils.provenance import write_run_meta

        write_run_meta(out_dir, extra={"kind": "drone_scale", "frames": str(frames_dir), "tape": str(tape_csv) if tape_csv else None,
                                       "flight_log": str(flight_log_csv) if flight_log_csv else None, "points_dir": str(pdir), "dtm": str(dtm) if dtm else None,
                                       "ground_z": ground_z, "normal": normal, "thresholds": {"baro": BARO_TOL, "s1_s2": S1_S2_TOL, "closure": CLOSURE_TOL,
                                       "anchor_min_points": ANCHOR_MIN_POINTS, "anchor_max_rms_m": ANCHOR_MAX_RMS_M, "anchor_max_loo_spread": ANCHOR_MAX_LOO_SPREAD},
                                       "n_frames": int(len(files)), "scale_sources": {kk: int(v) for kk, v in result["scale_source"].value_counts().items()}})
    except Exception:  # noqa: BLE001
        pass
    for s, g in result.groupby("series", sort=False):
        log(f"series {s}: {len(g)} frames, numeric {int(g.numeric.sum())}, H median {g.H_m.median():.1f} m "
            f"({', '.join(f'{kk} {v}' for kk, v in g.scale_source.value_counts().items())})"
            + (f", barometer flag on {int(g.baro_flag.sum())} frame(s)" if g.baro_flag.any() else ""))
    return result
