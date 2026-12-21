"""Open Forest Observatory (OFO) drone missions as inputs of the thesis's UAV protocol (journal 451).

The protocol code (build-drone-dataset, evaluate-drone) is not changed; this module only prepares its inputs from the
OFO data: frames undistorted with the exact camera model of the mission's Metashape project (a pinhole camera.json
without distortion; the 5-coefficient OpenCV model missed Metashape's r^8 term by up to 1.4 px in the corners, over
the 0.5 px recorded in journal 451, and the author chose the exact undistortion, journal 452), the flight height of
every frame, the frames of one flight line thinned to the protocol's 80-85 % overlap, and labels.csv from the
field-measured trees instead of clicks.  Pure functions here; downloads and DeepForest in prepare_mission.py.

Metashape frame camera (Metashape manual, appendix "Camera models"): for a point (X, Y, Z) in camera coordinates
    x = X/Z, y = Y/Z, r2 = x^2 + y^2
    x' = x (1 + K1 r2 + K2 r2^2 + K3 r2^3 + K4 r2^4) + P1 (r2 + 2x^2) + 2 P2 x y
    y' = y (1 + K1 r2 + K2 r2^2 + K3 r2^3 + K4 r2^4) + P2 (r2 + 2y^2) + 2 P1 x y
    u = w/2 + cx + x' f + x' B1 + y' B2,   v = h/2 + cy + y' f
with (u, v) measured from the image corner (the centre of the first pixel is 0.5, 0.5); OpenCV counts from the centre
of the first pixel, so its pixel is (u - 0.5, v - 0.5).  OpenCV's P1/P2 are Metashape's P2/P1.
"""
from __future__ import annotations

import http.client
import io
import math
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

OVERLAP_TARGET = 0.825  # the middle of the protocol's 80-85 % (docs/uav_field_protocol.md, section 2)
MIN_TREE_HEIGHT_M = 3.0  # the protocol's numeric set: trees >= 3 m
BOUNDARY_M = 3.0  # trees closer to the plot edge are not labelled: neighbours outside the plot were not measured
VISIBLE_RADIUS_M = 3.0  # journal 453: a labelled tree has no taller live field tree within this distance (field map only)


# ----------------------------------------------------------------------------- remote zip archives
class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP Range requests, so that zipfile can take single members
    out of a 25 GB archive (OFO's images) without downloading it."""

    def __init__(self, url: str, block: int = 1 << 20, timeout: float = 120.0, retries: int = 5):
        self.url, self.block, self.timeout, self.retries = url, block, timeout, retries
        self.pos, self.n_requests = 0, 0
        self._cache: dict[int, bytes] = {}
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        """Bytes [start, end) of the remote file.  A dropped connection is resumed from the last byte received, up to
        `retries` times with a growing pause: the OFO store dropped the same long read of mission 000333 three times
        (journal 474).  The bytes are the same whatever the number of requests."""
        out = bytearray()
        failures = 0
        while len(out) < end - start:
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={start + len(out)}-{end - 1}"})
            self.n_requests += 1
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out += r.read()
            except http.client.IncompleteRead as e:
                out += e.partial
            except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException):
                pass
            if len(out) < end - start:
                failures += 1
                if failures > self.retries:
                    raise IOError(f"range {start}-{end - 1} of {self.url}: {len(out)} bytes after {failures} attempts")
                time.sleep(min(30.0, 2.0 ** failures))
        if len(out) != end - start:
            raise IOError(f"range {start}-{end - 1} of {self.url}: got {len(out)} bytes")
        return bytes(out)

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n >= self.block:  # large reads (image data) go straight through
            data = self._get(self.pos, self.pos + n)
        else:  # small reads (zip headers) through a one-block cache
            b0 = self.pos // self.block
            if b0 not in self._cache:
                self._cache = {b0: self._get(b0 * self.block, min(self.size, (b0 + 1) * self.block))}
            off = self.pos - b0 * self.block
            data = self._cache[b0][off:off + n]
            if len(data) < n:
                data += self._get(self.pos + len(data), self.pos + n)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def open_remote_zip(url: str):
    import zipfile

    f = HttpFile(url)
    return zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16)), f


# ----------------------------------------------------------------------------- Metashape project
@dataclass
class Sensor:
    width: int
    height: int
    f: float
    cx: float = 0.0
    cy: float = 0.0
    b1: float = 0.0
    b2: float = 0.0
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    k4: float = 0.0
    p1: float = 0.0
    p2: float = 0.0


@dataclass
class ChunkTransform:
    """Internal chunk coordinates -> geocentric (EPSG:4978): X = s R x + t."""
    rotation: np.ndarray
    translation: np.ndarray
    scale: float

    def to_ecef(self, x_int: np.ndarray) -> np.ndarray:
        return self.scale * (np.asarray(x_int, float) @ self.rotation.T) + self.translation

    def to_internal(self, x_ecef: np.ndarray) -> np.ndarray:
        return (np.asarray(x_ecef, float) - self.translation) @ self.rotation / self.scale


def parse_cameras_xml(path: str | Path) -> tuple[dict[str, Sensor], ChunkTransform, pd.DataFrame]:
    """Sensors (adjusted calibration), the chunk transform and the aligned cameras: label (path of the image), name,
    sensor id and ``pose``, the 4x4 camera -> internal transform."""
    chunk = ET.parse(path).getroot().find("chunk")
    sensors = {}
    for s in chunk.find("sensors").findall("sensor"):
        cal = s.find("calibration")
        if cal is None:
            continue
        res = cal.find("resolution")
        vals = {k: float(cal.find(k).text) for k in ("f", "cx", "cy", "b1", "b2", "k1", "k2", "k3", "k4", "p1", "p2") if cal.find(k) is not None}
        sensors[s.get("id")] = Sensor(int(res.get("width")), int(res.get("height")), **vals)
    tr = chunk.find("transform")
    transform = ChunkTransform(np.array(tr.find("rotation").text.split(), float).reshape(3, 3),
                               np.array(tr.find("translation").text.split(), float), float(tr.find("scale").text))
    rows = []
    for c in chunk.iter("camera"):
        t = c.find("transform")
        if t is None:  # not aligned
            continue
        label = c.get("label").replace("\\", "/")
        rows.append({"label": label, "name": label.split("/")[-1], "sensor_id": c.get("sensor_id"),
                     "pose": np.array(t.text.split(), float).reshape(4, 4)})
    return sensors, transform, pd.DataFrame(rows)


def metashape_project(p_cam: np.ndarray, s: Sensor) -> np.ndarray:
    """(N, 3) points in camera coordinates -> (N, 2) pixels of the distorted frame, OpenCV convention.  Points behind
    the camera get NaN."""
    p = np.asarray(p_cam, float).reshape(-1, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    r2 = x * x + y * y
    radial = 1 + s.k1 * r2 + s.k2 * r2 ** 2 + s.k3 * r2 ** 3 + s.k4 * r2 ** 4
    xd = x * radial + s.p1 * (r2 + 2 * x * x) + 2 * s.p2 * x * y
    yd = y * radial + s.p2 * (r2 + 2 * y * y) + 2 * s.p1 * x * y
    u = s.width / 2 + s.cx + xd * s.f + xd * s.b1 + yd * s.b2 - 0.5
    v = s.height / 2 + s.cy + yd * s.f - 0.5
    out = np.c_[u, v]
    out[p[:, 2] <= 0] = np.nan
    return out


def opencv_project(xy_norm: np.ndarray, fx: float, fy: float, cx: float, cy: float, dist) -> np.ndarray:
    """OpenCV's 5-coefficient model (k1, k2, p1, p2, k3) for normalised undistorted points -> pixels."""
    k1, k2, p1, p2, k3 = dist
    x, y = np.asarray(xy_norm, float).T
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.c_[fx * xd + cx, fy * yd + cy]


def fit_opencv_camera(s: Sensor, grid: int = 61, margin: float = 0.02) -> tuple[dict, dict]:
    """camera.json (CameraCalibration: width, height, fx, fy, cx, cy, dist = k1, k2, p1, p2, k3) that reproduces the
    Metashape model: K from f, cx, cy and the affinity B1 (the 0.2 px skew B2 is dropped), the five distortion
    coefficients by linear least squares on a grid of normalised points that covers the frame.  Returns the camera
    and the fit report (largest and RMS pixel error over the grid)."""
    fx, fy = s.f + s.b1, s.f
    cx, cy = s.width / 2 + s.cx - 0.5, s.height / 2 + s.cy - 0.5
    # normalised undistorted points whose Metashape pixels cover the frame (and a little beyond)
    xs = np.linspace(-(s.width / 2) * (1 + margin), (s.width / 2) * (1 + margin), grid) / s.f
    ys = np.linspace(-(s.height / 2) * (1 + margin), (s.height / 2) * (1 + margin), grid) / s.f
    gx, gy = np.meshgrid(xs, ys)
    xy = np.c_[gx.ravel(), gy.ravel()]
    target = metashape_project(np.c_[xy, np.ones(len(xy))], s)
    x, y = xy.T
    r2 = x * x + y * y
    # u - fx x - cx = fx [x (k1 r2 + k2 r2^2 + k3 r2^3) + 2 p1 x y + p2 (r2 + 2x^2)], same for v with fy: linear
    a_u = fx * np.c_[x * r2, x * r2 ** 2, 2 * x * y, r2 + 2 * x * x, x * r2 ** 3]
    a_v = fy * np.c_[y * r2, y * r2 ** 2, r2 + 2 * y * y, 2 * x * y, y * r2 ** 3]
    b_u = target[:, 0] - (fx * x + cx)
    b_v = target[:, 1] - (fy * y + cy)
    coef, *_ = np.linalg.lstsq(np.r_[a_u, a_v], np.r_[b_u, b_v], rcond=None)
    k1, k2, p1, p2, k3 = (float(c) for c in coef)
    fitted = opencv_project(xy, fx, fy, cx, cy, (k1, k2, p1, p2, k3))
    err = np.hypot(*(fitted - target).T)
    inside = (target[:, 0] >= 0) & (target[:, 0] <= s.width - 1) & (target[:, 1] >= 0) & (target[:, 1] <= s.height - 1)
    camera = {"width": s.width, "height": s.height, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "dist": [k1, k2, p1, p2, k3]}
    report = {"max_error_px": float(err[inside].max()), "rms_error_px": float(np.sqrt((err[inside] ** 2).mean())),
              "grid_points": int(inside.sum()), "dropped_skew_b2_px": s.b2, "metashape": s.__dict__.copy()}
    return camera, report


SENSOR_FIX_TOL_PX = 60.0  # principal point offsets of these cameras are 20-35 px (missions 000434, 000337)


def fix_sensor_width(s: Sensor, width: int, height: int, tol_px: float = SENSOR_FIX_TOL_PX) -> tuple[Sensor, dict | None]:
    """The sensor for images of `width` x `height` px.  Mission 000337 (journal 471) stores a width of 4864 px for
    5472 x 3648 images, while its principal point is in the coordinates of the full frame: cx lies (5472 - 4864) / 2 =
    304 px off the stored centre, 21-35 px from the true one, as for the sensor of the same mission whose images really are
    4864 px wide (-23 px).  When the image differs only in width and the absolute principal point w/2 + cx lies within
    `tol_px` of the image centre, the sensor is taken as the full frame with the same absolute principal point; any other
    mismatch is an error.  Returns the sensor and a record of the fix (None when the sizes agree)."""
    import dataclasses

    if (width, height) == (s.width, s.height):
        return s, None
    shift = (width - s.width) / 2
    if height != s.height or abs(s.cx - shift) > tol_px:
        raise ValueError(f"images are {width}x{height}, the calibration is for {s.width}x{s.height} with the principal point "
                         f"{s.cx:+.1f} px off its centre: not a full-frame calibration with a wrong stored width")
    fixed = dataclasses.replace(s, width=width, cx=s.cx - shift)
    return fixed, {"stored_size": [s.width, s.height], "image_size": [width, height], "cx_stored": s.cx, "cx_fixed": fixed.cx}


def pinhole_camera(s: Sensor) -> dict:
    """camera.json of the undistorted frames: square pixels, focal length f, Metashape's principal point, no
    distortion (affinity B1 and skew B2 are taken out by the undistortion)."""
    return {"width": s.width, "height": s.height, "fx": s.f, "fy": s.f, "cx": s.width / 2 + s.cx - 0.5, "cy": s.height / 2 + s.cy - 0.5,
            "dist": []}


def pinhole_project(p_cam: np.ndarray, camera: dict) -> np.ndarray:
    """(N, 3) camera coordinates -> pixels of the undistorted frame; points behind the camera get NaN."""
    p = np.asarray(p_cam, float).reshape(-1, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.c_[camera["fx"] * p[:, 0] / p[:, 2] + camera["cx"], camera["fy"] * p[:, 1] / p[:, 2] + camera["cy"]]
    out[p[:, 2] <= 0] = np.nan
    return out


def undistort_maps(s: Sensor) -> tuple[np.ndarray, np.ndarray]:
    """cv2.remap maps from the undistorted pinhole frame (pinhole_camera) to the original frame: every output pixel
    looks up where Metashape's model puts its ray (exact, no fitted approximation)."""
    cam = pinhole_camera(s)
    u, v = np.meshgrid(np.arange(s.width, dtype=np.float64), np.arange(s.height, dtype=np.float64))
    xy1 = np.stack([(u - cam["cx"]) / cam["fx"], (v - cam["cy"]) / cam["fy"], np.ones_like(u)], axis=-1).reshape(-1, 3)
    src = metashape_project(xy1, s).reshape(s.height, s.width, 2)
    return src[..., 0].astype(np.float32), src[..., 1].astype(np.float32)


# ----------------------------------------------------------------------------- geometry of the frames
@lru_cache(maxsize=None)
def _transformer(src: int, dst: int):
    from pyproj import Transformer

    return Transformer.from_crs(src, dst, always_xy=True)


def camera_centres(cams: pd.DataFrame, chunk: ChunkTransform, epsg: int) -> pd.DataFrame:
    """Camera centres in a projected CRS (x, y) with ellipsoidal height z, the frame of the mission's DTM."""
    ecef = chunk.to_ecef(np.stack([t[:3, 3] for t in cams["pose"]]))
    lon, lat, h = _transformer(4978, 4979).transform(*ecef.T)
    x, y = _transformer(4326, epsg).transform(lon, lat)
    return cams.assign(x=x, y=y, z=h)


def to_ecef(points_xyz: np.ndarray, epsg: int) -> np.ndarray:
    """(N, 3) points: projected x, y and ellipsoidal z -> geocentric coordinates."""
    p = np.asarray(points_xyz, float).reshape(-1, 3)
    lon, lat = _transformer(epsg, 4326).transform(p[:, 0], p[:, 1])
    return np.c_[_transformer(4979, 4978).transform(lon, lat, p[:, 2])]


def ecef_to_camera(ecef: np.ndarray, pose: np.ndarray, chunk: ChunkTransform) -> np.ndarray:
    """Geocentric points -> coordinates of the camera whose camera -> internal transform is ``pose``."""
    inv = np.linalg.inv(pose)
    return chunk.to_internal(ecef) @ inv[:3, :3].T + inv[:3, 3]


def split_lines(centres: pd.DataFrame, max_turn_deg: float = 20.0, gap_factor: float = 3.0, min_frames: int = 5) -> pd.Series:
    """Flight lines of frames in capture order: a new line starts where the direction of travel turns by more than
    ``max_turn_deg`` from the line's direction, or where a step is longer than ``gap_factor`` median steps.  Lines
    shorter than ``min_frames`` get -1."""
    xy = centres[["x", "y"]].to_numpy(float)
    d = np.diff(xy, axis=0)
    step = np.hypot(*d.T)
    med = float(np.median(step)) if len(step) else 0.0
    line = np.zeros(len(xy), int)
    cur, direction = 0, None
    for i in range(1, len(xy)):
        di = d[i - 1]
        new = step[i - 1] > gap_factor * med
        if not new and direction is not None and step[i - 1] > 0:
            cosang = float(np.dot(direction, di) / (np.linalg.norm(direction) * step[i - 1]))
            new = cosang < math.cos(math.radians(max_turn_deg))
        if new:
            cur += 1
            direction = None
        elif step[i - 1] > 0:
            direction = di if direction is None else direction + di  # running direction of the line
        line[i] = cur
    counts = pd.Series(line).value_counts()
    return pd.Series([ln if counts[ln] >= min_frames else -1 for ln in line], index=centres.index)


def front_overlap(ground_ecef: np.ndarray, pose_a: np.ndarray, pose_b: np.ndarray, chunk: ChunkTransform, s: Sensor) -> float:
    """Front overlap of two frames at a ground point: 1 - (its image shift between the frames along the frame side the
    shift follows) / (that side in pixels)."""
    ua = metashape_project(ecef_to_camera(ground_ecef, pose_a, chunk), s)[0]
    ub = metashape_project(ecef_to_camera(ground_ecef, pose_b, chunk), s)[0]
    du, dv = np.abs(ub - ua)
    return float(1 - du / s.width) if du >= dv else float(1 - dv / s.height)


def thinning_factor(overlap_1: float, target: float = OVERLAP_TARGET, k_max: int = 10) -> tuple[int, float]:
    """Every k-th frame, k with the overlap 1 - k (1 - overlap of neighbours) closest to ``target``; ties -> smaller k."""
    step = 1 - overlap_1
    best = min(range(1, k_max + 1), key=lambda k: (round(abs(1 - k * step - target), 9), k))
    return best, 1 - best * step


# ----------------------------------------------------------------------------- field trees -> labels
def visible_from_above(xy: np.ndarray, heights: np.ndarray, radius_m: float = VISIBLE_RADIUS_M) -> np.ndarray:
    """Journal 453: True where no taller tree of the field map stands within ``radius_m`` (the crown is not under a
    taller neighbour's crown).  Uses the field map only: no image, no CHM, no model."""
    from scipy.spatial import cKDTree

    xy, h = np.asarray(xy, float), np.asarray(heights, float)
    kd = cKDTree(xy)
    return np.array([not any(h[j] > h[i] for j in kd.query_ball_point(xy[i], radius_m) if j != i) for i in range(len(h))])


def assign_boxes(tops_px: pd.DataFrame, boxes: pd.DataFrame, labelled: set, eligible: set) -> pd.DataFrame:
    """Journals 451 and 453: in one frame, each DeepForest box (highest score first) takes the tallest field tree whose
    projected top lies inside it; the pair is kept if that tree is labelled on this frame, is eligible (far enough from
    the plot edge, >= 3 m, visible from above) and has no box yet.  ``tops_px``: tree_id, u, v, height of all measured
    live trees that project into the frame."""
    out, taken = [], set()
    for b in boxes.sort_values("score", ascending=False).itertuples():
        inside = tops_px[(tops_px.u >= b.x0) & (tops_px.u <= b.x1) & (tops_px.v >= b.y0) & (tops_px.v <= b.y1)]
        if inside.empty:
            continue
        top = inside.loc[inside.height.idxmax()]
        if top.tree_id in taken or top.tree_id not in labelled or top.tree_id not in eligible:
            continue
        taken.add(top.tree_id)
        out.append({"tree_id": top.tree_id, "x": float(top.u), "y": float(top.v), "x0": float(b.x0), "y0": float(b.y0),
                    "x1": float(b.x1), "y1": float(b.y1), "score": float(b.score), "n_tops_in_box": int(len(inside))})
    return pd.DataFrame(out, columns=["tree_id", "x", "y", "x0", "y0", "x1", "y1", "score", "n_tops_in_box"])
