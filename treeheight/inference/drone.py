"""Raw UAV frame pairs (DJI and similar consumer drones): perspective geometry, no georeference.

Differences from the NEON path
    * frames are perspective JPEGs -> ``geometry.model = perspective``:  Z = f·B/d,  z = H − Z;
    * the ground itself has a large disparity d0 = f·B/H (hundreds of px); it is measured from the dominant
      image-to-image translation of SIFT matches, which also gives the flight direction and, with the
      EXIF altitude, the baseline B = d0·H/f when GPS positions are not precise enough;
    * patches are rotated so that the flight direction is the +x axis and scaled per crown so that the crown
      box fits into 256 − 2·32 px (the per-crown scale enters Stage 3 through an effective focal length);
    * crowns come from DeepForest or, for plantations / seedlings on bare ground, from an excess-green blob
      detector;
    * a classical keypoint baseline (thesis 4.5) is computed from the same SIFT matches for comparison.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Pre-shift height of the patch-B window for own UAV pairs; build-drone-dataset, predict-drone and the demo share it
# so that the frozen zero-shot and the inspection tools see the same network input (journal 365).  12 m since journal 564
# (was 3 m): the frozen models were trained with the pre-shift of a 12 m tree, and with 3 m the tall trees of the
# synthetic DJI Neo 2 flights needed disparities beyond the training range (journal 562, 563).
UAV_OFFSET_HEIGHT_M = 12.0

# sensor widths [mm] of common drone cameras: with the lens focal length of EXIF they give the focal length in pixels,
# preferred to the 35 mm equivalent, which cameras round to whole millimetres (journal 547)
SENSOR_WIDTH_MM = {
    "FC220": 6.17,  # Mavic Pro
    "FC2103": 6.17,  # Mavic Air
    "FC2204": 6.4,  # Mavic 2 Zoom
    "FC2403": 6.17,  # Mavic Air 2 (approx.)
    "FC3170": 6.4,  # Mavic Air 2
    "FC3411": 13.2,  # Air 2S
    "FC3582": 9.7,  # Mini 3 Pro
    "FC7303": 6.3,  # Mini 2
    "FC330": 6.17,  # Phantom 4
    "FC6310": 13.2,  # Phantom 4 Pro
    "FC6310S": 13.2,
    "L1D-20c": 13.2,  # Mavic 2 Pro
    "L2D-20c": 17.3,  # Mavic 3
    "M3E": 17.3,
    "FC8282": 17.3,  # Mavic 3 Enterprise (approx.)
    "FC9470": 6.40,  # Neo 2, 1/2-inch type: 3.05 mm -> 1906 px at 4000, as the rotation self-calibration (journal 547)
}
FULL_FRAME_DIAGONAL_MM = float(np.hypot(36.0, 24.0))  # the 35 mm equivalent focal length refers to this diagonal


@dataclass
class DroneFrameMeta:
    path: str
    width: int
    height: int
    model: str = ""
    focal_mm: float | None = None
    focal_35mm: float | None = None
    focal_px: float | None = None
    relative_altitude_m: float | None = None
    gps_altitude_m: float | None = None
    lat: float | None = None
    lon: float | None = None
    gimbal_pitch_deg: float | None = None
    flight_yaw_deg: float | None = None
    timestamp: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _xmp_float(xmp: str, key: str) -> float | None:
    m = re.search(rf'{key}="([-+0-9.]+)"', xmp) or re.search(rf"<drone-dji:{key.split(':')[-1]}>([-+0-9.]+)<", xmp)
    return float(m.group(1)) if m else None


def _gps_to_deg(value, ref) -> float | None:
    try:
        d, m, s = (float(v) for v in value)
    except Exception:
        return None
    deg = d + m / 60 + s / 3600
    return -deg if ref in ("S", "W") else deg


def read_drone_meta(path: str | Path) -> DroneFrameMeta:
    """EXIF (PIL) + DJI XMP (regex on the file head) -> focal length in px, altitude, GPS, gimbal pitch."""
    from PIL import ExifTags, Image

    path = Path(path)
    with Image.open(path) as im:
        w, h = im.size
        exif = im.getexif()
        tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
        try:
            ex = exif.get_ifd(0x8769)  # ExifIFD
            tags.update({ExifTags.TAGS.get(k, k): v for k, v in ex.items()})
        except Exception:
            pass
        try:
            gps = exif.get_ifd(0x8825)
            gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps.items()}
        except Exception:
            gps = {}
    meta = DroneFrameMeta(path=str(path), width=w, height=h, model=str(tags.get("Model", "")).strip())
    if tags.get("FocalLength") is not None:
        meta.focal_mm = float(tags["FocalLength"])
    if tags.get("FocalLengthIn35mmFilm"):
        meta.focal_35mm = float(tags["FocalLengthIn35mmFilm"])
    meta.timestamp = str(tags.get("DateTimeOriginal", tags.get("DateTime", "")))
    if gps:
        meta.lat = _gps_to_deg(gps.get("GPSLatitude"), gps.get("GPSLatitudeRef"))
        meta.lon = _gps_to_deg(gps.get("GPSLongitude"), gps.get("GPSLongitudeRef"))
        if gps.get("GPSAltitude") is not None:
            try:
                meta.gps_altitude_m = float(gps["GPSAltitude"])
            except Exception:
                pass
    # DJI XMP block (RelativeAltitude, GimbalPitchDegree, FlightYawDegree)
    try:
        head = path.read_bytes()[:400_000].decode("latin-1", errors="ignore")
        start = head.find("<x:xmpmeta")
        if start >= 0:
            xmp = head[start : head.find("</x:xmpmeta>", start) + 12]
            meta.relative_altitude_m = _xmp_float(xmp, "drone-dji:RelativeAltitude")
            meta.gimbal_pitch_deg = _xmp_float(xmp, "drone-dji:GimbalPitchDegree")
            meta.flight_yaw_deg = _xmp_float(xmp, "drone-dji:FlightYawDegree")
    except OSError:
        pass
    # focal length in pixels: lens focal length over the sensor width for a known camera, otherwise the 35 mm equivalent
    # over the frame diagonal.  Over the width (36 mm, before journal 547) the equivalent is right for 3:2 frames only and
    # ~4 % short for 4:3 ones (DJI Neo 2: 1778 instead of 1906 px)
    sensor = SENSOR_WIDTH_MM.get(meta.model)
    if meta.focal_mm and sensor:
        meta.focal_px = meta.focal_mm / sensor * w
    elif meta.focal_35mm:
        meta.focal_px = meta.focal_35mm / FULL_FRAME_DIAGONAL_MM * float(np.hypot(w, h))
    return meta


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


# ------------------------------------------------------------------ matching
def load_rgb(path: str | Path) -> np.ndarray:
    """uint8 (H,W,3) RGB."""
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def sift_matches(img_a: np.ndarray, img_b: np.ndarray, max_dim: int = 2000, n_features: int = 8000, ratio: float = 0.75) -> pd.DataFrame:
    """SIFT + ratio test between two RGB frames; returns matches in full-resolution pixel coordinates."""
    import cv2

    scale = min(1.0, max_dim / max(img_a.shape[:2]))
    ga = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY)
    if scale < 1.0:
        ga = cv2.resize(ga, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gb = cv2.resize(gb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=n_features)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return pd.DataFrame(columns=["xa", "ya", "xb", "yb"])
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    rows = []
    for m in matcher.knnMatch(da, db, k=2):
        if len(m) == 2 and m[0].distance < ratio * m[1].distance:
            pa, pb = ka[m[0].queryIdx].pt, kb[m[0].trainIdx].pt
            rows.append((pa[0] / scale, pa[1] / scale, pb[0] / scale, pb[1] / scale))
    return pd.DataFrame(rows, columns=["xa", "ya", "xb", "yb"])


def dominant_translation(matches: pd.DataFrame, mad_k: float = 4.0) -> tuple[float, float, int, pd.DataFrame]:
    """Robust dominant displacement A->B (dx, dy) in px, number of inliers and the inlier matches."""
    if len(matches) == 0:
        raise ValueError("no matches")
    dx = (matches["xb"] - matches["xa"]).to_numpy()
    dy = (matches["yb"] - matches["ya"]).to_numpy()
    mx, my = np.median(dx), np.median(dy)
    mad = np.median(np.hypot(dx - mx, dy - my)) + 1e-6
    inl = np.hypot(dx - mx, dy - my) < mad_k * mad + 2.0
    m = matches[inl].copy()
    m["dx"], m["dy"] = dx[inl], dy[inl]
    return float(np.median(dx[inl])), float(np.median(dy[inl])), int(inl.sum()), m


# ------------------------------------------------------------- crown detection
def detect_crowns_green(img: np.ndarray, downscale: int = 4, min_area_px: int = 400, max_area_frac: float = 0.05, thresh: float | None = None) -> pd.DataFrame:
    """Excess-green blobs (seedlings / crowns on snow, soil or grass) -> boxes in full-res pixels."""
    import cv2

    small = cv2.resize(img, None, fx=1 / downscale, fy=1 / downscale, interpolation=cv2.INTER_AREA).astype(np.float32)
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    exg = 2 * g - r - b
    if thresh is None:
        exg8 = np.clip((exg - exg.min()) / (np.ptp(exg) + 1e-6) * 255, 0, 255).astype(np.uint8)
        t, mask = cv2.threshold(exg8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        mask = (exg > thresh).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rows = []
    max_area = max_area_frac * mask.size
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area * 1.0 < min_area_px / downscale**2 or area > max_area:
            continue
        rows.append({"x0": x * downscale, "y0": y * downscale, "x1": (x + w) * downscale, "y1": (y + h) * downscale, "score": 1.0})
    return pd.DataFrame(rows, columns=["x0", "y0", "x1", "y1", "score"])


def detect_crowns_deepforest(path: str | Path, min_score: float = 0.3, patch_size: int = 800, downscale: float = 1.0) -> pd.DataFrame:
    """DeepForest on a plain image; ``downscale`` (e.g. 5 for a 2 cm GSD flight) brings the GSD close to NEON's 10 cm."""
    import cv2

    from deepforest import main as df_main

    model = df_main.deepforest()
    model.load_model(model_name="weecology/deepforest-tree")
    img = load_rgb(path)
    if downscale != 1.0:
        img = cv2.resize(img, None, fx=1 / downscale, fy=1 / downscale, interpolation=cv2.INTER_AREA)
    # RGB: the DeepForest 2.1 docstring says BGR, but its own file reader gives RGB, and a BGR array finds 133 instead of
    # 1192 crowns (score >= 0.3) on a 200 m HARV window (journal 443)
    preds = model.predict_tile(image=np.ascontiguousarray(img), patch_size=patch_size, patch_overlap=0.1)
    if preds is None or len(preds) == 0:
        return pd.DataFrame(columns=["x0", "y0", "x1", "y1", "score"])
    preds = preds[preds["score"] >= min_score]
    return pd.DataFrame({"x0": preds["xmin"] * downscale, "y0": preds["ymin"] * downscale, "x1": preds["xmax"] * downscale, "y1": preds["ymax"] * downscale, "score": preds["score"]}).reset_index(drop=True)


# ------------------------------------------------------------- camera calibration
@dataclass
class CameraCalibration:
    """Pinhole intrinsics + OpenCV distortion of a drone camera (chessboard calibration, Zhang 2000; journal 370).

    Frames are undistorted with the same matrix (``newCameraMatrix = K``), so ``fx`` is the focal length of the
    undistorted frames and clicked pixels are mapped with :meth:`undistort_points`."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, ...] = ()
    rms_px: float | None = None
    n_images: int | None = None

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @classmethod
    def load(cls, path: str | Path) -> "CameraCalibration":
        import json

        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["dist"] = tuple(float(v) for v in d.get("dist", ()))
        return cls(**d)

    def save(self, path: str | Path) -> Path:
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path

    def _check_size(self, width: int, height: int) -> None:
        if (int(width), int(height)) != (self.width, self.height):
            raise ValueError(f"frame size {width}x{height} differs from the calibration images {self.width}x{self.height}")

    def undistort_image(self, img: np.ndarray) -> np.ndarray:
        import cv2

        self._check_size(img.shape[1], img.shape[0])
        if not any(self.dist):
            return img
        return cv2.undistort(img, self.matrix, np.asarray(self.dist, np.float64), None, self.matrix)

    def undistort_points(self, pts) -> np.ndarray:
        """(N,2) pixel coordinates of the original frame -> pixel coordinates of the undistorted frame."""
        import cv2

        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        if not any(self.dist) or not len(pts):
            return pts.copy()
        return cv2.undistortPoints(pts.reshape(-1, 1, 2), self.matrix, np.asarray(self.dist, np.float64), P=self.matrix).reshape(-1, 2)


def find_board_corners(image_paths, board: tuple[int, int] = (9, 6)) -> tuple[list, tuple[int, int], list[str]]:
    """Sub-pixel inner chessboard corners of every image where the whole board is found -> (corners, (w, h), used paths)."""
    import cv2

    corners, used, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    for p in image_paths:
        gray = cv2.cvtColor(load_rgb(p), cv2.COLOR_RGB2GRAY)
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif (gray.shape[1], gray.shape[0]) != size:
            raise ValueError(f"{p}: calibration images must all have the same size {size}")
        found, c = cv2.findChessboardCorners(gray, board, flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            corners.append(cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), crit).reshape(-1, 2))
            used.append(str(p))
    if size is None:
        raise ValueError("no calibration images")
    return corners, size, used


def calibrate_from_points(image_points: list, image_size: tuple[int, int], board: tuple[int, int] = (9, 6), square_m: float = 0.025,
                          min_images: int = 8) -> CameraCalibration:
    """OpenCV calibrateCamera (Zhang 2000) on chessboard corners; k1, k2, p1, p2, k3 distortion."""
    import cv2

    if len(image_points) < min_images:
        raise ValueError(f"only {len(image_points)} usable chessboard images, need at least {min_images}")
    objp = np.zeros((board[0] * board[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : board[0], 0 : board[1]].T.reshape(-1, 2) * square_m
    obj = [objp] * len(image_points)
    img = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in image_points]
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, tuple(int(v) for v in image_size), None, None)
    return CameraCalibration(width=int(image_size[0]), height=int(image_size[1]), fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]),
                             cy=float(K[1, 2]), dist=tuple(float(v) for v in np.ravel(dist)), rms_px=float(rms), n_images=len(image_points))


# --------------------------------------------------------------- patch extraction
def _patch_to_image_matrix(center_xy: tuple[float, float], angle_rad: float, scale: float, size: int) -> np.ndarray:
    """3x3 map patch pixel -> image pixel:  source = center + scale * R(angle) @ (p - half)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    half = size / 2.0
    a11, a12, a21, a22 = scale * c, -scale * s, scale * s, scale * c
    return np.array([[a11, a12, center_xy[0] - (a11 + a12) * half], [a21, a22, center_xy[1] - (a21 + a22) * half], [0.0, 0.0, 1.0]])


def _sample_patch(img: np.ndarray, patch_to_img: np.ndarray, size: int, scale: float) -> np.ndarray:
    """(3,size,size) float32 in [0,1] sampled through a 3x3 patch->image map (affine or projective); outside = 0.

    Downscaled patches (``scale`` > 1) are Gaussian pre-filtered with sigma = (scale - 1) / 2 source px (the
    anti-aliasing rule of scikit-image ``rescale``): ``warpAffine`` silently treats INTER_AREA as INTER_LINEAR
    (journal 371), which aliased every downscaled UAV patch, while the NEON training patches are read at native GSD."""
    import cv2

    m = np.asarray(patch_to_img, np.float64)
    src = img
    sigma = 0.5 * (scale - 1.0) if scale > 1.0 else 0.0
    if sigma > 0.05:
        corners = m @ np.array([[0.0, size, 0.0, size], [0.0, 0.0, size, size], [1.0, 1.0, 1.0, 1.0]])
        corners = corners[:2] / corners[2]
        pad = int(np.ceil(3 * sigma)) + 2
        x0 = int(max(np.floor(corners[0].min()) - pad, 0))
        x1 = int(min(np.ceil(corners[0].max()) + pad + 1, img.shape[1]))
        y0 = int(max(np.floor(corners[1].min()) - pad, 0))
        y1 = int(min(np.ceil(corners[1].max()) + pad + 1, img.shape[0]))
        if x1 <= x0 or y1 <= y0:
            return np.zeros((3, size, size), np.float32)
        src = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), sigma)
        m = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]]) @ m  # image -> crop coordinates
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    if np.allclose(m[2], [0.0, 0.0, 1.0]):
        out = cv2.warpAffine(src, m[:2], (size, size), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        out = cv2.warpPerspective(src, m, (size, size), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (np.transpose(out, (2, 0, 1)).astype(np.float32) / 255.0).copy()


def extract_aligned_patch(img: np.ndarray, center_xy: tuple[float, float], angle_rad: float, scale: float, size: int) -> np.ndarray:
    """Patch whose +x axis points along ``angle_rad`` in the image, sampled at ``scale`` source px per patch px.

    Returns float32 (3,size,size) in [0,1]; pixels outside the frame are 0.
    """
    return _sample_patch(img, _patch_to_image_matrix(center_xy, angle_rad, scale, size), size, scale)


def extract_homography_patch(img_b: np.ndarray, homography_ab, center_xy_a: tuple[float, float], angle_rad: float, scale: float,
                             size: int) -> np.ndarray:
    """Patch of frame B after aligning it to frame A through the ground homography A->B (plane + parallax, journal 370):
    the window is placed in frame-A coordinates, so the ground coincides with patch A and only parallax remains."""
    m = np.asarray(homography_ab, np.float64).reshape(3, 3) @ _patch_to_image_matrix(center_xy_a, angle_rad, scale, size)
    return _sample_patch(img_b, m, size, scale)


@dataclass
class DronePairGeometry:
    focal_px: float
    altitude_m: float
    baseline_m: float
    ground_disparity_px: float
    direction_xy: tuple[float, float]  # unit vector of the baseline in image A (+x of the patches); crowns in B move along -u
    n_matches: int
    source: str
    align: str = "translation"  # translation: B window shifted in the raw frame | ground: frame B aligned to A by the ground homography
    homography: tuple[float, ...] | None = None  # ground homography A->B, row-major 3x3 (align = ground)
    rotation_deg: float | None = None  # camera rotation between the two frames (align = ground)
    normal_tilt_deg: float | None = None  # ground-plane normal vs the optical axis of frame A (align = ground)
    n_ground_inliers: int | None = None
    baseline_gps_m: float | None = None  # GPS baseline, recorded for the consistency check only (align = ground)

    def window_shift(self, offset_height_m: float) -> tuple[float, float]:
        """(d_pre, shift): disparity [px] of a point ``offset_height_m`` above the ground, and how far the B window is
        moved along -u in the frame the B patch is sampled from (the raw frame, or frame B aligned to the ground of A)."""
        d_pre = self.focal_px * self.baseline_m / max(self.altitude_m - offset_height_m, 1.0)
        return d_pre, (d_pre - self.ground_disparity_px if self.align == "ground" else d_pre)


def solve_pair_geometry(meta_a: DroneFrameMeta, meta_b: DroneFrameMeta, matches: pd.DataFrame, altitude_m=None, focal_px=None, baseline_m=None) -> DronePairGeometry:
    """Ground disparity + flight direction from the matches; f from EXIF/argument; B from GPS or d0·H/f."""
    dx, dy, n, _ = dominant_translation(matches)
    d0 = float(np.hypot(dx, dy))
    if d0 < 1:
        raise ValueError("frames do not move relative to each other (ground disparity < 1 px)")
    u = (dx / d0, dy / d0)
    f = float(focal_px or meta_a.focal_px or 0.0)
    if f <= 0:
        raise ValueError("focal length in px unknown: pass focal_px (EXIF has no usable focal length)")
    H = float(altitude_m or meta_a.relative_altitude_m or 0.0)
    if H <= 0:
        raise ValueError("flight altitude above ground unknown: pass altitude_m (no DJI RelativeAltitude in EXIF)")
    if baseline_m:
        B, src = float(baseline_m), "argument"
    elif None not in (meta_a.lat, meta_a.lon, meta_b.lat, meta_b.lon) and haversine_m(meta_a.lat, meta_a.lon, meta_b.lat, meta_b.lon) > 0.5:
        B, src = haversine_m(meta_a.lat, meta_a.lon, meta_b.lat, meta_b.lon), "gps"
    else:
        B, src = d0 * H / f, "ground_disparity"
    # ground disparity implied by the ground point x_B = x_A - d: matches give x_B - x_A = -d along u, i.e. the
    # crowns move *against* the dominant translation; the geometry code needs the +x axis = direction of the baseline
    return DronePairGeometry(focal_px=f, altitude_m=H, baseline_m=B, ground_disparity_px=d0, direction_xy=(-u[0], -u[1]), n_matches=n, source=src)


# ------------------------------------------------------------ ground-plane alignment (plane + parallax, journal 370)
def _apply_homography(hm: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ph = np.c_[pts, np.ones(len(pts))] @ np.asarray(hm, np.float64).T
    return ph[:, :2] / ph[:, 2:3]


def ground_homography(matches: pd.DataFrame, thresh_px: float = 3.0, seed_frac: float = 0.35, iters: int = 3,
                      min_inliers: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Homography A->B of the ground plane and its inlier mask.

    Seen from a nadir camera the ground is the farthest surface and has the smallest displacement along the flight
    direction: RANSAC is seeded with the lowest ``seed_frac`` of the matches by displacement along the dominant motion,
    re-seeded by the residual w.r.t. the current plane (this removes the spatially varying part of a camera rotation),
    and finally refined by least squares on all matches within ``thresh_px``."""
    import cv2

    if len(matches) < min_inliers:
        raise ValueError(f"ground plane: only {len(matches)} matches")
    pa = matches[["xa", "ya"]].to_numpy(np.float64)
    pb = matches[["xb", "yb"]].to_numpy(np.float64)
    disp = pb - pa
    direction = np.median(disp, axis=0)
    norm = float(np.linalg.norm(direction))
    if norm < 1.0:
        raise ValueError("frames do not move relative to each other (median displacement < 1 px)")
    direction /= norm
    along = disp @ direction
    hm = None
    for _ in range(iters):
        seed = along <= np.quantile(along, seed_frac)
        if seed.sum() < 8:
            raise ValueError("ground plane: too few seed matches")
        hm, _ = cv2.findHomography(pa[seed], pb[seed], cv2.RANSAC, thresh_px, maxIters=5000, confidence=0.999)
        if hm is None:
            raise ValueError("ground plane: RANSAC found no homography")
        along = (pb - _apply_homography(hm, pa)) @ direction  # residual parallax: ~0 on the ground, > 0 above it
    inl = np.linalg.norm(pb - _apply_homography(hm, pa), axis=1) < thresh_px
    if inl.sum() >= 8:
        refined, _ = cv2.findHomography(pa[inl], pb[inl], 0)
        if refined is not None:
            hm = refined
            inl = np.linalg.norm(pb - _apply_homography(hm, pa), axis=1) < thresh_px
    if inl.sum() < min_inliers:
        raise ValueError(f"ground plane: {int(inl.sum())} inliers < {min_inliers}")
    return hm / hm[2, 2], inl


def decompose_ground_homography(hm: np.ndarray, camera_matrix: np.ndarray, pts_a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Physical (R, t, n) of a ground homography (Malis & Vargas 2007): X_B = R X_A + t, ground plane n.X_A = 1, i.e. t is
    in units of the plane distance.  Solutions that put the ground points behind either camera are dropped; of the rest
    the one whose normal is closest to the optical axis of the near-nadir camera A is taken."""
    import cv2

    num, rs, ts, ns = cv2.decomposeHomographyMat(np.asarray(hm, np.float64), np.asarray(camera_matrix, np.float64))
    rays = np.c_[pts_a, np.ones(len(pts_a))] @ np.linalg.inv(camera_matrix).T
    best, best_nz = None, -np.inf
    for i in range(num):
        rot, t, n = np.asarray(rs[i]), np.asarray(ts[i]).ravel(), np.asarray(ns[i]).ravel()
        s = rays @ n
        if np.mean(s > 0) < 0.9:
            continue
        x_b = (rays / s[:, None]) @ rot.T + t
        if np.mean(x_b[:, 2] > 0) < 0.9:
            continue
        if n[2] > best_nz:
            best, best_nz = (rot, t, n), float(n[2])
    if best is None:
        raise ValueError("ground plane: no physically valid homography decomposition")
    return best


def solve_pair_geometry_ground(meta_a: DroneFrameMeta, meta_b: DroneFrameMeta, matches: pd.DataFrame, altitude_m=None, camera_matrix=None,
                               focal_px=None, image_size: tuple[int, int] | None = None, thresh_px: float = 3.0, min_inliers: int = 30,
                               max_rotation_deg: float = 10.0, max_normal_tilt_deg: float = 15.0) -> DronePairGeometry:
    """Ground-aligned pair geometry for gimbal-less drones without GPS (journal 370).

    The ground homography and its decomposition with K separate the camera rotation between the frames from the
    translation; the ground disparity of the translation alone is d_g = f * |C_xy| (C = centre of camera B in camera-A
    coordinates, in units of the plane distance), the baseline B = d_g * H / f, and a crown of height h has the residual
    parallax p = d_g * h / (H - h) after the ground alignment.  A GPS baseline, when present, is only recorded."""
    if camera_matrix is not None:
        k = np.asarray(camera_matrix, np.float64)
        f = float(focal_px or k[0, 0])
    else:
        f = float(focal_px or meta_a.focal_px or 0.0)
        if f <= 0:
            raise ValueError("focal length in px unknown: pass focal_px or a camera calibration")
        w, h = image_size or (meta_a.width, meta_a.height)
        k = np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])
    alt = float(altitude_m or meta_a.relative_altitude_m or 0.0)
    if alt <= 0:
        raise ValueError("flight altitude above ground unknown: pass altitude_m (no DJI RelativeAltitude in EXIF)")
    hm, inl = ground_homography(matches, thresh_px, min_inliers=min_inliers)
    rot, t, n = decompose_ground_homography(hm, k, matches[["xa", "ya"]].to_numpy(np.float64)[inl])
    rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0))))
    tilt_deg = float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))))
    if rot_deg > max_rotation_deg:
        raise ValueError(f"camera rotation between the frames {rot_deg:.1f} deg > {max_rotation_deg:g}")
    if tilt_deg > max_normal_tilt_deg:
        raise ValueError(f"ground normal {tilt_deg:.1f} deg from the optical axis > {max_normal_tilt_deg:g}")
    c_xy = (-rot.T @ t)[:2]
    d_g = f * float(np.linalg.norm(c_xy))
    if d_g < 1.0:
        raise ValueError("ground disparity of the translation < 1 px")
    u = c_xy / np.linalg.norm(c_xy)
    b_gps = None
    if None not in (meta_a.lat, meta_a.lon, meta_b.lat, meta_b.lon):
        b_gps = haversine_m(meta_a.lat, meta_a.lon, meta_b.lat, meta_b.lon)
    return DronePairGeometry(focal_px=f, altitude_m=alt, baseline_m=d_g * alt / f, ground_disparity_px=d_g, direction_xy=(float(u[0]), float(u[1])),
                             n_matches=int(len(matches)), source="ground_homography", align="ground",
                             homography=tuple(float(v) for v in np.ravel(hm)), rotation_deg=rot_deg, normal_tilt_deg=tilt_deg,
                             n_ground_inliers=int(inl.sum()), baseline_gps_m=b_gps)


def ground_parallax_matches(matches: pd.DataFrame, geom: DronePairGeometry, tol_px: float = 3.0) -> pd.DataFrame:
    """Matches of a ground-aligned pair rewritten as translation-only displacements for :func:`keypoint_baseline`: the
    residual parallax p w.r.t. the ground homography (along -u) plus the translation ground disparity d_g.  Matches off
    the parallax line by more than ``tol_px`` (mismatches) are dropped."""
    pa = matches[["xa", "ya"]].to_numpy(np.float64)
    pb = matches[["xb", "yb"]].to_numpy(np.float64)
    r = _apply_homography(np.linalg.inv(np.asarray(geom.homography).reshape(3, 3)), pb) - pa
    u = np.asarray(geom.direction_xy, np.float64)
    p = -(r @ u)
    ok = (np.abs(r @ np.array([-u[1], u[0]])) < tol_px) & (p > -tol_px)
    d = geom.ground_disparity_px + p[ok]
    return pd.DataFrame({"xa": pa[ok, 0], "ya": pa[ok, 1], "dx": -u[0] * d, "dy": -u[1] * d})


def keypoint_baseline(boxes: pd.DataFrame, inliers: pd.DataFrame, geom: DronePairGeometry, ring_px: float = 60.0) -> pd.DataFrame:
    """Thesis 4.5 baseline: per crown, height from the SIFT disparities inside the box vs the ground ring."""
    ux, uy = -geom.direction_xy[0], -geom.direction_xy[1]  # A->B translation direction
    d = inliers["dx"].to_numpy() * ux + inliers["dy"].to_numpy() * uy  # disparity along the baseline (px)
    xa, ya = inliers["xa"].to_numpy(), inliers["ya"].to_numpy()
    fB = geom.focal_px * geom.baseline_m
    out = []
    for r in boxes.itertuples():
        inside = (xa >= r.x0) & (xa <= r.x1) & (ya >= r.y0) & (ya <= r.y1)
        ring = (xa >= r.x0 - ring_px) & (xa <= r.x1 + ring_px) & (ya >= r.y0 - ring_px) & (ya <= r.y1 + ring_px) & ~inside
        if inside.sum() < 1 or ring.sum() < 3:
            out.append(np.nan)
            continue
        d_top = np.percentile(d[inside], 90)
        d_ground = np.median(d[ring])
        z_top = geom.altitude_m - fB / max(d_top, 1e-3)
        z_ground = geom.altitude_m - fB / max(d_ground, 1e-3)
        out.append(float(z_top - z_ground))
    res = boxes.copy()
    res["height_keypoints_m"] = out
    return res


def aligned_crown_bbox(width: float, height: float, scale: float, patch_size: int) -> tuple[float, float, float, float]:
    """Conservative square for any UAV baseline rotation, identical to the historical dataset builder."""
    half = patch_size / 2.0
    ext = 0.5 * float(np.hypot(width, height)) / scale
    return half - ext, half - ext, half + ext, half + ext


def run_drone_pair(
    pipeline,
    frame_a: str | Path,
    frame_b: str | Path,
    boxes: pd.DataFrame | None = None,
    detector: str = "green",
    altitude_m: float | None = None,
    focal_px: float | None = None,
    baseline_m: float | None = None,
    offset_height_m: float | None = None,
    min_score: float = 0.3,
    deepforest_downscale: float = 1.0,
    batch_size: int = 8,
    log=print,
    z0_mode: str | None = None,
    target_gsd_m: float | None = None,
    align: str = "translation",
    camera: "CameraCalibration | str | Path | None" = None,
) -> tuple[pd.DataFrame, dict]:
    """Full pipeline on two raw drone frames -> per-crown heights (network + keypoint baseline).

    Uses the frozen UAV evaluation settings of evaluate-drone: perspective geometry, ``z0_mode`` ring_median (unless
    given), pre-shift ``UAV_OFFSET_HEIGHT_M`` (unless given) and the optional ``target_gsd_m``, ``align`` and ``camera``
    of build-drone-dataset.  With a camera calibration both frames are undistorted first and user ``boxes`` (pixels of
    the original frame A) are mapped into the undistorted frame; the returned boxes are in undistorted pixels.
    The caller's pipeline is not modified (journal 365: the demo shares one pipeline between its NEON and UAV tabs)."""
    import copy

    if align not in ("translation", "ground"):
        raise ValueError(f"align must be 'translation' or 'ground', got {align!r}")
    calib = CameraCalibration.load(camera) if isinstance(camera, (str, Path)) else camera
    base = pipeline
    pipeline = copy.copy(base)
    pipeline.cfg = copy.deepcopy(base.cfg)
    pipeline.cfg.geometry.z0_mode = z0_mode or "ring_median"
    pipeline.cfg.geometry.z1_region = "bbox"
    meta_a, meta_b = read_drone_meta(frame_a), read_drone_meta(frame_b)
    img_a, img_b = load_rgb(frame_a), load_rgb(frame_b)
    if calib is not None:
        img_a, img_b = calib.undistort_image(img_a), calib.undistort_image(img_b)
        focal_px = focal_px or calib.fx
        if boxes is not None and len(boxes):
            boxes = undistort_boxes(boxes, calib)
    matches = sift_matches(img_a, img_b)
    if align == "ground":
        geom = solve_pair_geometry_ground(meta_a, meta_b, matches, altitude_m, calib.matrix if calib is not None else None, focal_px,
                                          image_size=(img_a.shape[1], img_a.shape[0]))
        inliers = ground_parallax_matches(matches, geom)
    else:
        geom = solve_pair_geometry(meta_a, meta_b, matches, altitude_m, focal_px, baseline_m)
        _, _, _, inliers = dominant_translation(matches)
    log(f"pair geometry: f={geom.focal_px:.0f} px, H={geom.altitude_m:.1f} m, B={geom.baseline_m:.2f} m ({geom.source}), ground disparity {geom.ground_disparity_px:.1f} px from {geom.n_matches} matches")
    if boxes is None:
        if detector == "deepforest":
            if calib is not None:
                raise ValueError("DeepForest reads the file itself: pass --boxes or use the green detector together with a camera calibration")
            boxes = detect_crowns_deepforest(frame_a, min_score, downscale=deepforest_downscale)
        else:
            boxes = detect_crowns_green(img_a)
    boxes = boxes.reset_index(drop=True)
    boxes["in_frame"] = False
    log(f"{len(boxes)} crowns")

    cfg = pipeline.cfg
    size = cfg.data.patch_size
    inner = size - 2 * cfg.data.margin_px
    h_off = UAV_OFFSET_HEIGHT_M if offset_height_m is None else offset_height_m
    min_scale = max(1.0, target_gsd_m * geom.focal_px / geom.altitude_m) if target_gsd_m else 1.0
    d_pre, shift = geom.window_shift(h_off)  # d_pre: disparity of a crown of h_off metres (original px)
    ux, uy = geom.direction_xy
    angle = float(np.arctan2(uy, ux))  # rotate so that the baseline direction becomes +x
    from ..geometry import ScaleCalibration

    scale_calib = ScaleCalibration(model="perspective", altitude_m=geom.altitude_m, gsd_m=geom.altitude_m / geom.focal_px,
                                   baseline_m=geom.baseline_m)
    pipeline.calib = scale_calib
    if getattr(getattr(pipeline, "model", None), "kind", "") == "hybrid":
        pipeline.model = copy.copy(base.model)
        pipeline.model.calib = scale_calib
    pipeline.cfg.geometry.model = "perspective"

    rows = []
    buf = []

    def flush():
        if not buf:
            return
        pa = np.stack([b["pa"] for b in buf])
        pb = np.stack([b["pb"] for b in buf])
        bb = np.stack([b["bbox"] for b in buf])
        pred = pipeline.predict_batch(
            pa, pb, bb,
            altitude_m=[geom.altitude_m] * len(buf),
            baseline_m=[geom.baseline_m] * len(buf),
            gsd_m=[b["gsd_eff"] for b in buf],
            disp_offset_px=[b["offset"] for b in buf],
        )
        for j, b in enumerate(buf):
            row = {"idx": b["idx"], "height_pred_m": float(pred["height"][j]), "z1": float(pred["z1"][j]), "z0": float(pred["z0"][j]), "scale": b["scale"],
                   # empty-pixel shares of the two windows, the quantity of the 20 % rule of build-drone-dataset (journal 449)
                   "bad_a": float((pa[j].max(0) == 0).mean()), "bad_b": float((pb[j].max(0) == 0).mean())}
            if "alpha" in pred:  # hybrid: the fused height above, both branches and the gate alongside (journal 449)
                row.update({"height_stereo_m": float(pred["height_stereo"][j]), "height_app_m": float(pred["height_app"][j]),
                            "alpha": float(pred["alpha"][j])})
            rows.append(row)
        buf.clear()

    H_img, W_img = img_a.shape[:2]

    def in_frame(cx, cy, scale) -> bool:  # rotated window fully inside the frame (bounding circle test)
        rad = scale * size / np.sqrt(2)
        return cx - rad >= 0 and cy - rad >= 0 and cx + rad <= W_img and cy + rad <= H_img

    for idx, r in boxes.iterrows():
        w, h = r.x1 - r.x0, r.y1 - r.y0
        scale = max(min_scale, max(w, h) / inner)
        cx, cy = 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)
        pa = extract_aligned_patch(img_a, (cx, cy), angle, scale, size)
        # crowns in B are displaced against the baseline direction: shift the B window along -u (by d_pre in the raw
        # frame B, by d_pre - d_g in frame B aligned to the ground of A)
        cxb, cyb = cx - ux * shift, cy - uy * shift
        if geom.align == "ground":
            pb = extract_homography_patch(img_b, geom.homography, (cxb, cyb), angle, scale, size)
            cxb, cyb = _apply_homography(np.reshape(geom.homography, (3, 3)), np.array([[cxb, cyb]]))[0]
        else:
            pb = extract_aligned_patch(img_b, (cxb, cyb), angle, scale, size)
        boxes.loc[idx, "in_frame"] = bool(in_frame(cx, cy, scale) and in_frame(cxb, cyb, scale))
        bbox = aligned_crown_bbox(w, h, scale, size)
        buf.append({"idx": idx, "pa": pa, "pb": pb, "bbox": np.asarray(bbox, np.float32), "scale": scale, "gsd_eff": geom.altitude_m * scale / geom.focal_px, "offset": d_pre / scale})
        if len(buf) >= batch_size:
            flush()
    flush()
    res = (pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["idx", "height_pred_m", "z1", "z0", "scale", "bad_a", "bad_b"])).set_index("idx").sort_index()
    out = boxes.join(res)
    out = keypoint_baseline(out, inliers, geom)
    info = {"geometry": asdict(geom), "meta_a": meta_a.to_dict(), "meta_b": meta_b.to_dict(), "d_pre_px": d_pre, "offset_height_m": h_off,
            "z0_mode": pipeline.cfg.geometry.z0_mode, "target_gsd_m": target_gsd_m, "align": align,
            "camera": asdict(calib) if calib is not None else None, "n_boxes": int(len(boxes))}
    return out, info


def undistort_boxes(boxes: pd.DataFrame, calib: CameraCalibration) -> pd.DataFrame:
    """Axis-aligned boxes x0,y0,x1,y1 of the original frame -> bounding boxes of their undistorted corners."""
    out = boxes.copy()
    corners = np.stack([boxes[["x0", "y0"]].to_numpy(float), boxes[["x1", "y0"]].to_numpy(float),
                        boxes[["x0", "y1"]].to_numpy(float), boxes[["x1", "y1"]].to_numpy(float)], axis=1)  # (N,4,2)
    und = calib.undistort_points(corners.reshape(-1, 2)).reshape(-1, 4, 2)
    out["x0"], out["y0"] = und[:, :, 0].min(1), und[:, :, 1].min(1)
    out["x1"], out["y1"] = und[:, :, 0].max(1), und[:, :, 1].max(1)
    return out
