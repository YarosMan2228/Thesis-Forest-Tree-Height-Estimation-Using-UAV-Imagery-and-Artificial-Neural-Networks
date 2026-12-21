"""Model side of the app (journals 443, 445, 449; updated to thesis v24).  Both modes run on top of the ``treeheight``
package of the main branch:

* orthophoto - one top-down image (GeoTIFF, or JPG/PNG with its pixel size) is read at the 0.10 m of the training data,
  DeepForest finds the crowns, and the appearance network (``single_image_multi5``) estimates the height of each crown
  from a 25.6 m window centred on it, as in the NEON instances (outside the image the window is zero, and a window with
  more than 20 % empty or saturated pixels gets no height, the thesis's bad-pixel rule);
* drone photos - a series of 2-20 overlapping photos of one flight goes through
  ``treeheight.inference.drone.run_drone_pair`` pair by pair with one of the thesis's final pair models (FT4 by default,
  FT or frozen T2-R on choice), aligned on the ground plane with ``z0_mode="zero"`` (ground plane of the pair, journal
  473/524), and the boxes of one crown in different photos are joined into trees (``series.py``).

Every request gets its own job folder with previews and the results as JSON, CSV and, for a georeferenced orthophoto,
GeoJSON.  The uploaded originals are deleted once a job is done; nothing leaves the machine.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import secrets
import threading
import time
from pathlib import Path

import numpy as np

TARGET_GSD_M = 0.10            # pixel size of the NEON training data
PATCH_PX = 256                 # 25.6 m window at 0.10 m
EDGE_PX = 16
MAX_WORK_PIXELS = 64_000_000   # after resampling to 0.10 m, i.e. up to 800 m x 800 m
RAW_PIXEL_CAP = 1_000_000_000  # pixels of the uploaded image itself, checked before decoding
PREVIEW_MAX_SIDE = 2000
GSD_RANGE_M = (0.01, 0.5)
ALTITUDE_RANGE_M = (2.0, 500.0)
FOCAL_RANGE_PX = (100.0, 20000.0)
SCORE_RANGE = (0.05, 0.95)
MAX_BAD_PIXEL_FRAC = 0.2       # 5.3.4 of the thesis: patches with more empty or saturated pixels are excluded
MIN_MATCHES = 30               # minimum ground-plane inliers / matches
DEEPFOREST_REPO = "weecology/deepforest-tree"
DEFAULT_PAIR_MODEL = "ft4"
PAIR_MODELS: dict[str, dict[str, str]] = {
    "ft4": {
        "label": "FT4 (Riga 4 sites, DJI Neo 2)",
        "ckpt": "runs/ft_own_riga_616/FINAL4_all_sites/model/best.pt",
        "sha256": "f59052daf1edd518f689e3bcff7e83542876c2d97095651de7d4b473db67524c",
    },
    "ft": {
        "label": "FT (Riga 3 sites, park test)",
        "ckpt": "runs/ft_own_riga_595/FINAL_all_sites/model/best.pt",
        "sha256": "26eb0f87546b86385827bcc471f82644d064556d25773d340d8f03cc3d68a642",
    },
    "t2r": {
        "label": "T2-R (zero-shot, NEON rendered)",
        "ckpt": "runs/render_hybrid_tex_s0/best.pt",
        "sha256": "1ed17a5572a010a695c250f8d629f9fc8e0b7646c447104331bcf3083406365a",
    },
}
MIN_SCORE = 0.5                # DeepForest confidence of the crowns the models were trained and tested on
MAX_PHOTOS = 20                # photos of one series (journal 445)
SERIES_PREVIEW_MAX_SIDE = 1600
APPEARANCE_CKPT = "runs/single_image_multi5/best.pt"
PAIR_CKPT = PAIR_MODELS[DEFAULT_PAIR_MODEL]["ckpt"]


class AppError(Exception):
    """An input problem the user can fix; ``code`` selects the translated message on the page.  ``detail`` is plain
    English for the console and the API and never contains server paths."""

    def __init__(self, code: str, detail: str, status: int = 422):
        super().__init__(detail)
        self.code, self.detail, self.status = code, detail, status


def check_range(value: float | None, lo: float, hi: float, code: str, what: str) -> float | None:
    """None stays None; anything else must be a finite number within [lo, hi]."""
    if value is None:
        return None
    if not (isinstance(value, (int, float)) and math.isfinite(value) and lo <= value <= hi):
        raise AppError(code, f"{what} must be between {lo:g} and {hi:g}.")
    return float(value)


# ------------------------------------------------------------------ pure helpers (tested without the models)
def to_uint8(img: np.ndarray) -> np.ndarray:
    """(H, W, 3) of any numeric type -> uint8 with a 2-98 % stretch per band (for 16-bit or float orthophotos)."""
    if img.dtype == np.uint8:
        return img
    out = np.empty(img.shape, np.uint8)
    for c in range(img.shape[2]):
        band = img[..., c].astype(np.float32)
        lo, hi = np.nanpercentile(band, 2), np.nanpercentile(band, 98)
        out[..., c] = np.clip((band - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    return out


def work_size(width: int, height: int, gsd_m: float) -> tuple[int, int]:
    """Size of the image at 0.10 m, after the checks on the raw and on the work size."""
    if width * height > RAW_PIXEL_CAP:
        raise AppError("image_too_large", f"The image has {width * height / 1e6:.0f} million pixels; the limit is {RAW_PIXEL_CAP / 1e6:.0f}.")
    f = gsd_m / TARGET_GSD_M
    w, h = int(round(width * f)), int(round(height * f))
    if w * h > MAX_WORK_PIXELS:
        raise AppError("image_too_large", f"The area is {w * h * TARGET_GSD_M ** 2 / 1e4:.0f} ha; the limit is 64 ha.")
    if w < PATCH_PX or h < PATCH_PX:
        raise AppError("image_too_small", "The image must cover at least 25.6 m x 25.6 m.")
    return w, h


def check_gsd(gsd_m: float | None, warnings: list[str]) -> float:
    if gsd_m is None:
        raise AppError("pixel_size_missing", "The pixel size is unknown: enter it in metres, for example 0.05.")
    if not (math.isfinite(gsd_m) and GSD_RANGE_M[0] <= gsd_m <= GSD_RANGE_M[1]):
        raise AppError("pixel_size_out_of_range", f"A pixel size of {gsd_m:g} m is outside 0.01-0.5 m.")
    if not 0.02 <= gsd_m <= 0.3:
        warnings.append("pixel_size_unusual")
    return float(gsd_m)


def resample_to_target(img: np.ndarray, gsd_m: float) -> tuple[np.ndarray, float]:
    """An image in memory -> 0.10 m per pixel; returns the image and the factor (work pixels per original pixel)."""
    import cv2

    w, h = work_size(img.shape[1], img.shape[0], gsd_m)
    if w == img.shape[1] and h == img.shape[0]:
        return img, 1.0
    f = w / img.shape[1]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC), f


def read_ortho(path: Path, gsd_m: float | None) -> tuple[np.ndarray, float, float, dict | None, list[str]]:
    """Uploaded orthophoto -> (RGB uint8 at 0.10 m, work pixels per original pixel, original pixel size [m],
    georeferencing, warnings).  The size is checked before any pixel is decoded.  A GeoTIFF in a projected system gives
    its own pixel size, converted to metres; it is read directly at 0.10 m, and its nodata pixels become zero (they then
    count as bad pixels)."""
    warnings: list[str] = []
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        import rasterio
        from rasterio.enums import Resampling

        try:
            with rasterio.open(path) as r:
                if r.count < 3:
                    raise AppError("bands", "The GeoTIFF must have three colour bands (RGB).")
                geo = None
                if r.crs is not None and not r.transform.is_identity:
                    geo = {"crs": r.crs.to_string(), "transform": list(r.transform)[:6], "projected": bool(r.crs.is_projected)}
                    if r.crs.is_projected:
                        unit = float(r.crs.linear_units_factor[1] or 1.0)  # metres per unit of the coordinate system
                        gsd_file = float((abs(r.transform.a) + abs(r.transform.e)) / 2) * unit
                        if gsd_m is not None and abs(gsd_m - gsd_file) > 0.05 * gsd_file:
                            warnings.append("pixel_size_from_file")
                        gsd_m = gsd_file
                gsd = check_gsd(gsd_m, warnings)
                w, h = work_size(r.width, r.height, gsd)
                factor = w / r.width
                resampling = Resampling.average if w < r.width else Resampling.cubic
                img = to_uint8(np.transpose(r.read([1, 2, 3], out_shape=(3, h, w), resampling=resampling), (1, 2, 0)))
                mask = r.dataset_mask(out_shape=(h, w), resampling=Resampling.nearest)
                if (mask == 0).any():
                    img = img.copy()
                    img[mask == 0] = 0
        except rasterio.errors.RasterioIOError as e:
            raise AppError("unreadable", "The file could not be read as a GeoTIFF.") from e
        return img, factor, gsd, geo, warnings
    if suffix in (".jpg", ".jpeg", ".png"):
        from PIL import Image

        guard = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None  # opening reads only the header; work_size below is the size check (under the decode lock)
        try:
            with Image.open(path) as im:
                gsd = check_gsd(gsd_m, warnings)
                orig_w, orig_h = im.size
                w, h = work_size(orig_w, orig_h, gsd)
                if im.format == "JPEG":
                    im.draft("RGB", (w, h))  # decode a JPEG directly at a reduced scale where possible (changes im.size)
                arr = np.asarray(im.convert("RGB"))
        except (OSError, Image.DecompressionBombError) as e:
            raise AppError("unreadable", "The file could not be read as an image.") from e
        finally:
            Image.MAX_IMAGE_PIXELS = guard
        f_decoded = arr.shape[1] / orig_w  # the draft may have decoded at 1/2, 1/4 or 1/8
        img, _ = resample_to_target(arr, gsd / f_decoded)
        return img, img.shape[1] / orig_w, gsd, None, warnings
    raise AppError("unsupported_file", "Upload a GeoTIFF, JPG or PNG image.")


def bad_pixel_fraction(patch: np.ndarray) -> float:
    """Share of pixels that are empty (all channels 0) or saturated (all >= 0.999): the thesis's rule
    (``treeheight.data.patches.bad_pixel_fraction``); ``patch`` is (3, H, W) in [0, 1]."""
    zero = np.all(patch <= 0.0, axis=0)
    sat = np.all(patch >= 0.999, axis=0)
    return float((zero | sat).mean())


def crop_patch(img: np.ndarray, cx: float, cy: float, size: int = PATCH_PX) -> tuple[np.ndarray, bool, float]:
    """``size`` x ``size`` window centred on (cx, cy); outside the image it is zero, as the thesis reads its patches ->
    float32 (3, size, size) in [0, 1], whether it reached outside the image, and its bad-pixel share."""
    h, w = img.shape[:2]
    x0, y0 = int(round(cx)) - size // 2, int(round(cy)) - size // 2
    xs0, ys0, xs1, ys1 = max(0, x0), max(0, y0), min(w, x0 + size), min(h, y0 + size)
    out = np.zeros((size, size, 3), np.float32)
    if xs1 > xs0 and ys1 > ys0:
        out[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = img[ys0:ys1, xs0:xs1]
    padded = (xs0, ys0, xs1, ys1) != (x0, y0, x0 + size, y0 + size)
    patch = out.transpose(2, 0, 1) / 255.0
    return patch, padded, bad_pixel_fraction(patch)


def pixel_to_map(transform: list[float], factor: float, x: float, y: float) -> tuple[float, float]:
    """Work-image pixel (0.10 m grid) -> map coordinates with the affine transform (a, b, c, d, e, f) of the upload."""
    a, b, c, d, e, f = transform
    ox, oy = x / factor, y / factor
    return a * ox + b * oy + c, d * ox + e * oy + f


def to_lonlat(crs: str, xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    from rasterio.warp import transform as warp

    lon, lat = warp(crs, "EPSG:4326", xs, ys)
    return list(lon), list(lat)


def summary(heights: list[float | None]) -> dict:
    v = np.array([h for h in heights if h is not None and math.isfinite(h)], float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median_m": float(np.median(v)), "p90_m": float(np.percentile(v, 90)), "max_m": float(v.max())}


def pair_error_code(message: str) -> str:
    """The reason a pair could not be aligned (text of treeheight.inference.drone) -> a code the page translates."""
    m = message.lower()
    if "rotation" in m:
        return "rotation"
    if "normal" in m:
        return "tilt"
    if "do not move" in m or "disparity" in m and "< 1 px" in m:
        return "no_motion"
    if "match" in m or "inlier" in m or "no homography" in m:
        return "few_matches"
    return "not_aligned"


def write_exports(job_dir: Path, crowns: list[dict], geo: dict | None) -> list[str]:
    """crowns.csv always; crowns.geojson (WGS 84 points with the height) when the crowns have lon/lat."""
    fields = [k for k in ("id", "height_m", "score", "x0", "y0", "x1", "y1", "crown_width_m", "edge", "bad_pixels",
                          "map_x", "map_y", "lon", "lat") if any(k in c for c in crowns)]
    with open(job_dir / "crowns.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for c in crowns:
            w.writerow({k: ("" if c.get(k) is None else c.get(k)) for k in fields})
    out = ["crowns.csv"]
    if crowns and all("lon" in c for c in crowns):
        feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [c["lon"], c["lat"]]},
                  "properties": {k: c.get(k) for k in ("id", "height_m", "score", "crown_width_m", "edge")}} for c in crowns]
        (job_dir / "crowns.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats,
                                                            "source_crs": (geo or {}).get("crs")}), encoding="utf-8")
        out.append("crowns.geojson")
    return out


def write_series_exports(job_dir: Path, trees: list[dict], predictions: list[dict], pair_rows: list[dict], names: list[str],
                         boxes: list[np.ndarray], tree_of: dict) -> list[str]:
    """trees.csv (one row per tree), observations.csv (one row per pair prediction of a crown box), pairs.csv."""
    def write(name, fields, rows):
        with open(job_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})

    def box_cols(k, b):
        return dict(zip(("x0", "y0", "x1", "y1"), (round(float(v), 1) for v in boxes[k][b])))

    write("trees.csv", ["tree", "height_m", "sd_m", "n_pairs", "n_pairs_edge", "n_photos", "photo", "x0", "y0", "x1", "y1", "score"],
          [{**t, "photo": names[t["photo"]], **box_cols(t["photo"], t["box"])} for t in trees])
    write("observations.csv", ["photo", "box", "tree", "x0", "y0", "x1", "y1", "photo_b", "step", "height_m", "height_stereo_m",
                               "height_app_m", "alpha", "outside_a", "outside_b", "usable"],
          [{**p, "photo": names[p["photo"]], "photo_b": names[p["photo_b"]], "tree": tree_of[(p["photo"], p["box"])],
            "height_m": round(p["height_m"], 2), **box_cols(p["photo"], p["box"])} for p in predictions])
    write("pairs.csv", ["photo_a", "photo_b", "step", "status", "reason", "n_boxes", "n_used", "baseline_m", "ground_disparity_px",
                        "n_matches", "rotation_deg", "align"], pair_rows)
    return ["trees.csv", "observations.csv", "pairs.csv"]


def save_preview(img: np.ndarray, path: Path, max_side: int = PREVIEW_MAX_SIDE) -> float:
    """JPEG preview with the longer side at most ``max_side``; returns preview pixels per image pixel."""
    from PIL import Image

    s = min(1.0, max_side / max(img.shape[:2]))
    im = Image.fromarray(img)
    if s < 1.0:
        im = im.resize((max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), Image.LANCZOS)
    im.save(path, quality=85)
    return s


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deepforest_cached() -> bool:
    """True when DeepForest's Hugging Face config and weights are already in the local cache."""
    try:
        from huggingface_hub import try_to_load_from_cache

        cfg = try_to_load_from_cache(DEEPFOREST_REPO, "config.json")
        if not (isinstance(cfg, str) and Path(cfg).exists()):
            return False
        for fname in ("model.safetensors", "pytorch_model.bin"):
            w = try_to_load_from_cache(DEEPFOREST_REPO, fname)
            if isinstance(w, str) and Path(w).exists():
                return True
        return False
    except Exception:
        return False


def _opt(value) -> float | None:
    v = float(value)
    return round(v, 3) if math.isfinite(v) else None


# ------------------------------------------------------------------ the engine
class Engine:
    """Loads the models once (lazily) and runs the two modes; one job at a time on the GPU, one large image decoded
    at a time."""

    APP_ID = "treeheight-site"

    def __init__(self, repo: Path, jobs_dir: Path, device: str = "auto", appearance_ckpt: str = APPEARANCE_CKPT,
                 pair_ckpt: str | None = None, hash_now: bool = False):
        self.repo, self.jobs_dir, self.device_name = Path(repo), Path(jobs_dir), device
        self.appearance_path = self.repo / appearance_ckpt
        self._custom_pair_ckpt = pair_ckpt
        self.pair_path = self.repo / (pair_ckpt or PAIR_CKPT)
        self._lock = threading.Lock()
        self._decode_lock = threading.Lock()
        self._app = self._pair = self._detector = None
        self._pair_key: str | None = None
        self._pair_hashes: dict[str, str] = {}
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        if hash_now:
            threading.Thread(target=self._hash_all_pairs, daemon=True).start()

    def _pair_spec(self, model_key: str | None = None) -> tuple[str, Path, str, str]:
        key = (model_key or DEFAULT_PAIR_MODEL).strip().lower()
        if key not in PAIR_MODELS:
            raise AppError("model_invalid", f"Unknown drone model: {model_key!r}.")
        spec = PAIR_MODELS[key]
        path = self.pair_path if (key == DEFAULT_PAIR_MODEL and self._custom_pair_ckpt is not None) else self.repo / spec["ckpt"]
        return key, path, spec["label"], spec["sha256"]

    def _hash_pair(self, model_key: str = DEFAULT_PAIR_MODEL) -> str:
        key, path, _, _ = self._pair_spec(model_key)
        if key not in self._pair_hashes:
            self._pair_hashes[key] = sha256(path)
        return self._pair_hashes[key]

    def _hash_all_pairs(self) -> None:
        for key in PAIR_MODELS:
            _, path, _, _ = self._pair_spec(key)
            if path.exists():
                self._hash_pair(key)

    # -- status
    def health(self) -> dict:
        import torch

        models_info = {}
        for key in PAIR_MODELS:
            _, path, label, expected_sha = self._pair_spec(key)
            h = self._pair_hashes.get(key)
            models_info[key] = {
                "label": label,
                "available": path.exists(),
                "sha256_ok": None if h is None else h == expected_sha,
            }
        default_info = models_info[DEFAULT_PAIR_MODEL]
        return {
            "app": self.APP_ID,
            "ready": self.appearance_path.exists() and any(m["available"] for m in models_info.values()),
            "device": "cuda" if (self.device_name != "cpu" and torch.cuda.is_available()) else "cpu",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "appearance_model": self.appearance_path.parent.name if self.appearance_path.exists() else None,
            "pair_model": default_info["label"] if default_info["available"] else None,
            "default_pair_model": DEFAULT_PAIR_MODEL,
            "pair_models": models_info,
            "pair_model_sha256_ok": default_info["sha256_ok"],
            "detector_cached": deepforest_cached(),
            "loaded_pair_model": self._pair_key,
            "loaded": {"appearance": self._app is not None, "pair": self._pair is not None, "detector": self._detector is not None},
        }

    # -- lazy loading
    def _device(self):
        from treeheight.utils.seed import resolve_device

        return resolve_device(self.device_name)

    def appearance(self):
        if self._app is None:
            if not self.appearance_path.exists():
                raise AppError("model_missing", "The appearance model was not found in the main repository.", 503)
            from treeheight.training.checkpoint import model_from_checkpoint

            model, _, _ = model_from_checkpoint(self.appearance_path, self._device(), None)
            self._app = model.eval()
        return self._app

    def pair_pipeline(self, model_key: str | None = None):
        """Verified thesis pair model (FT4, FT or frozen T2-R); refused if the checkpoint SHA-256 differs."""
        key, path, label, expected_sha = self._pair_spec(model_key)
        if not path.exists():
            raise AppError("model_missing", f"The pair model {label} was not found in the main repository.", 503)
        if self._hash_pair(key) != expected_sha:
            raise AppError("model_changed", f"{path.name} does not match the recorded SHA-256 of {label}.", 503)
        if self._pair is None or self._pair_key != key:
            if self._pair is not None:
                import torch

                self._pair = None
                self._pair_key = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            from treeheight.inference.pipeline import TreeHeightPipeline

            self._pair = TreeHeightPipeline.from_checkpoint(path, device=self.device_name)
            self._pair_key = key
        return self._pair

    def detector(self):
        if self._detector is None:
            from deepforest import main as df_main

            try:
                m = df_main.deepforest()
                m.load_model(model_name=DEEPFOREST_REPO)
                m.create_trainer(logger=False, enable_progress_bar=False)  # no lightning_logs/ next to the site
            except Exception as e:  # noqa: BLE001
                raise AppError(
                    "detector_missing",
                    "Could not load the DeepForest crown detector weights. Start the server once with internet access (--online) to cache them.",
                    503,
                ) from e
            self._detector = m
        return self._detector

    def detect(self, img: np.ndarray, min_score: float) -> list[tuple[float, float, float, float, float]]:
        """DeepForest boxes (x0, y0, x1, y1, score) on an RGB image near 0.10 m per pixel.  The array goes in as RGB: the
        docstring of DeepForest 2.1 says BGR, but its own file reader gives RGB and BGR input loses most crowns."""
        preds = self.detector().predict_tile(image=np.ascontiguousarray(img), patch_size=400, patch_overlap=0.1)
        if preds is None or len(preds) == 0:
            return []
        preds = preds[preds["score"] >= min_score]
        return [(float(r.xmin), float(r.ymin), float(r.xmax), float(r.ymax), float(r.score)) for r in preds.itertuples()]

    def new_job(self) -> tuple[str, Path]:
        job = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(6)
        d = self.jobs_dir / job
        d.mkdir(parents=True)
        return job, d

    # -- orthophoto
    def run_ortho(self, path: Path, job: str, job_dir: Path, gsd_m: float | None = None, min_score: float = MIN_SCORE) -> dict:
        import torch

        t0 = time.time()
        with self._decode_lock:
            work, factor, gsd, geo, warnings = read_ortho(path, gsd_m)
        with self._lock:
            boxes = self.detect(work, min_score)
            if not boxes:
                raise AppError("no_crowns", "No tree crowns were found. Check that the image looks straight down at trees.")
            model = self.appearance()
            dev = next(model.parameters()).device
            patches, padded, bad = zip(*[crop_patch(work, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes])
            heights: list[float] = []
            with torch.no_grad():
                for i in range(0, len(patches), 32):
                    x = torch.as_tensor(np.stack(patches[i:i + 32]), device=dev)
                    heights += [float(v) for v in model(x)["height"].float().cpu()]
        h, w = work.shape[:2]
        crowns = []
        for k, (b, hm, pd_, bf) in enumerate(zip(boxes, heights, padded, bad), start=1):
            edge = pd_ or b[0] < EDGE_PX or b[1] < EDGE_PX or b[2] > w - EDGE_PX or b[3] > h - EDGE_PX
            usable = bf <= MAX_BAD_PIXEL_FRAC
            crowns.append({"id": k, "x0": round(b[0], 1), "y0": round(b[1], 1), "x1": round(b[2], 1), "y1": round(b[3], 1),
                           "score": round(b[4], 3), "height_m": round(max(hm, 0.0), 2) if usable else None,
                           "crown_width_m": round(((b[2] - b[0]) + (b[3] - b[1])) / 2 * TARGET_GSD_M, 1), "edge": bool(edge),
                           "bad_pixels": round(bf, 3)})
        if geo is not None:
            xs, ys = zip(*[pixel_to_map(geo["transform"], factor, (c["x0"] + c["x1"]) / 2, (c["y0"] + c["y1"]) / 2) for c in crowns])
            for c, x, y in zip(crowns, xs, ys):
                c["map_x"], c["map_y"] = round(x, 2 if geo["projected"] else 7), round(y, 2 if geo["projected"] else 7)
            lon, lat = to_lonlat(geo["crs"], list(xs), list(ys))
            for c, lo, la in zip(crowns, lon, lat):
                c["lon"], c["lat"] = round(lo, 7), round(la, 7)
        if any(c["edge"] and c["height_m"] is not None for c in crowns):
            warnings.append("edge_crowns")
        if any(c["height_m"] is None for c in crowns):
            warnings.append("crowns_no_window")
        scale = save_preview(work, job_dir / "preview.jpg")
        files = write_exports(job_dir, crowns, geo)
        result = {"job": job, "mode": "ortho", "model": "appearance (single_image_multi5)", "image": {
            "width": w, "height": h, "gsd_m": TARGET_GSD_M, "source_gsd_m": gsd, "georeferenced": geo is not None,
            "crs": (geo or {}).get("crs"), "area_ha": round(w * h * TARGET_GSD_M ** 2 / 1e4, 2)},
            "preview": {"file": "preview.jpg", "scale": scale}, "crowns": crowns,
            "summary": summary([c["height_m"] for c in crowns]), "warnings": warnings, "files": files,
            "seconds": round(time.time() - t0, 1)}
        (job_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return result

    # -- a series of drone photos (journals 445, 449; updated to thesis v24: ground alignment, z0_mode=zero, FT4/FT/T2-R)
    def run_series(self, paths: list[Path], names: list[str], job: str, job_dir: Path, altitude_m: float | None = None,
                   focal_px: float | None = None, camera: Path | None = None, min_score: float = MIN_SCORE,
                   model: str | None = None, progress=None) -> dict:
        """2-20 photos of one flight: crowns in every photo, pairs with steps 1 and 2 through ``run_drone_pair`` with
        the selected thesis model (FT4 by default; FT or frozen T2-R on choice), ground-plane alignment (with camera.json
        when given, or EXIF/entered focal length otherwise) and ``z0_mode="zero"`` (ground plane of the pair, journal
        473/524).  Boxes of one crown in different photos are joined into a tree (``series.py``); tree height = mean
        over its usable pairs.  ``progress(**state)`` is called before every step and may raise to cancel."""
        import cv2
        import pandas as pd

        from treeheight.inference.drone import CameraCalibration, load_rgb, read_drone_meta, run_drone_pair, undistort_boxes

        from . import series

        t0 = time.time()
        progress = progress or (lambda **kw: None)
        model_key, _, model_label, expected_sha = self._pair_spec(model)
        n = len(paths)
        if not 2 <= n <= MAX_PHOTOS:
            raise AppError("photo_count", f"Upload 2 to {MAX_PHOTOS} photos of one flight.")
        for p in paths:
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                raise AppError("unsupported_file", "Upload the photos as JPG, PNG or TIFF.")
        order = series.order_photos(names)
        paths, names = [paths[i] for i in order], [names[i] for i in order]
        metas = []
        for p, name in zip(paths, names):
            try:
                metas.append(read_drone_meta(p))
            except Exception as e:  # noqa: BLE001 - any unreadable photo is the user's to fix
                raise AppError("unreadable", f"The photo {name} could not be read.") from e
        calib = None
        if camera is not None:
            try:
                calib = CameraCalibration.load(camera)
                size = (int(calib.width), int(calib.height))
            except Exception as e:  # noqa: BLE001 - malformed files raise many kinds of errors
                raise AppError("bad_camera", "The camera file could not be read.") from e
            first = (metas[0].width, metas[0].height)
            if None not in first and tuple(first) != size:
                raise AppError("bad_camera", f"The camera file is for {size[0]} x {size[1]} photos, these are {first[0]} x {first[1]}.")
        alts = [altitude_m or m.relative_altitude_m for m in metas]
        if any(not a or a <= 0 for a in alts):
            raise AppError("altitude_missing", "Enter the flight height above the ground in metres.")
        for a in alts:
            check_range(a, *ALTITUDE_RANGE_M, "altitude_invalid", "The flight height in metres")
        f_px = focal_px or (calib.fx if calib is not None else None) or metas[0].focal_px
        if not f_px:
            raise AppError("focal_missing", "The focal length is unknown: upload camera.json or enter it in pixels.")
        check_range(f_px, *FOCAL_RANGE_PX, "focal_invalid", "The focal length in pixels")
        align = "ground"
        pairs = series.pairs_of(n)
        total = n + len(pairs)
        log: list[str] = []
        warnings: list[str] = [] if calib is not None else ["no_camera"]
        raw_boxes, boxes, scores, shapes, greys, downs, previews = [], [], [], [], [], [], []
        predictions: list[dict] = []
        links: list = []
        pair_rows: list[dict] = []
        with self._lock:
            pipeline = self.pair_pipeline(model_key)
            for k, p in enumerate(paths):
                progress(stage="detect", done=k, total=total, photo=k + 1, photos=n)
                try:
                    img = load_rgb(p)
                    show = calib.undistort_image(img) if calib is not None else img
                except ValueError as e:
                    raise AppError("bad_camera", f"The camera file does not fit the photo {names[k]}.") from e
                except Exception as e:  # noqa: BLE001
                    raise AppError("unreadable", f"The photo {names[k]} could not be read.") from e
                down = max(1.0, TARGET_GSD_M / (alts[k] / f_px))
                small = img if down == 1.0 else cv2.resize(img, None, fx=1 / down, fy=1 / down, interpolation=cv2.INTER_AREA)
                raw = pd.DataFrame([(x0 * down, y0 * down, x1 * down, y1 * down, s) for x0, y0, x1, y1, s in self.detect(small, min_score)],
                                   columns=["x0", "y0", "x1", "y1", "score"])
                canon = undistort_boxes(raw, calib) if calib is not None and len(raw) else raw
                raw_boxes.append(raw)
                boxes.append(canon[["x0", "y0", "x1", "y1"]].to_numpy(float).reshape(-1, 4))
                scores.append(canon["score"].to_numpy(float))
                shapes.append(show.shape[:2])
                g = show if down == 1.0 else cv2.resize(show, None, fx=1 / down, fy=1 / down, interpolation=cv2.INTER_AREA)
                greys.append(cv2.cvtColor(g, cv2.COLOR_RGB2GRAY))
                downs.append(down)
                previews.append(save_preview(show, job_dir / f"preview_{k}.jpg", max_side=SERIES_PREVIEW_MAX_SIDE))
            if not any(len(b) for b in boxes):
                raise AppError("no_crowns", "No tree crowns were found in the photos.")
            for m, (i, j, step) in enumerate(pairs):
                progress(stage="pair", done=n + m, total=total, pair=m + 1, pairs=len(pairs), a=i + 1, b=j + 1)
                row = {"a": i, "b": j, "step": step}
                if not len(raw_boxes[i]):
                    pair_rows.append({**row, "status": "no_crowns_a", "reason": "no crowns in photo A"})
                    continue
                alt = altitude_m or 0.5 * (alts[i] + alts[j])  # protocol: the flight height of a pair is the mean of A and B
                try:
                    res, info = run_drone_pair(pipeline, paths[i], paths[j], boxes=raw_boxes[i], altitude_m=alt,
                                               focal_px=f_px, camera=calib, align=align, z0_mode="zero",
                                               target_gsd_m=TARGET_GSD_M, log=log.append)
                except ValueError as e:
                    pair_rows.append({**row, "status": pair_error_code(str(e)), "reason": str(e)})
                    continue
                geom = info["geometry"]
                if align == "translation" and int(geom.get("n_matches") or 0) < MIN_MATCHES:
                    pair_rows.append({**row, "status": "few_matches", "reason": f"{geom.get('n_matches')} matches < {MIN_MATCHES}"})
                    continue
                heights = res["height_pred_m"].to_numpy(float)
                stereo = res["height_stereo_m"].to_numpy(float) if "height_stereo_m" in res else np.full(len(res), np.nan)
                app_h = res["height_app_m"].to_numpy(float) if "height_app_m" in res else np.full(len(res), np.nan)
                alpha = res["alpha"].to_numpy(float) if "alpha" in res else np.full(len(res), np.nan)
                used = 0
                exact = {"bad_a", "bad_b"} <= set(res.columns)  # the thesis rule on the sampled windows (main, journal 449)
                for b, r in enumerate(res.itertuples()):
                    if exact:
                        fa, fb = float(r.bad_a), float(r.bad_b)
                    else:
                        fa, fb = series.window_fractions((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, float(r.scale), geom,
                                                         info["d_pre_px"], shapes[i], shapes[j])
                    ok = bool(math.isfinite(heights[b]) and max(fa, fb) <= series.MAX_OUTSIDE)
                    used += ok
                    predictions.append({"photo": i, "box": b, "photo_b": j, "step": step, "height_m": float(heights[b]),
                                        "height_stereo_m": _opt(stereo[b]), "height_app_m": _opt(app_h[b]), "alpha": _opt(alpha[b]),
                                        "outside_a": round(fa, 3), "outside_b": round(fb, 3), "usable": ok})
                sim = series.crown_similarity(greys[i], greys[j], boxes[i], boxes[j], downs[i], downs[j])
                for a_, b_, c in series.mutual_best(series.link_cost(boxes[i], boxes[j], heights, geom, sim)):
                    links.append(((i, a_), (j, b_), c))
                pair_rows.append({**row, "status": "ok", "n_boxes": int(len(res)), "n_used": used,
                                  **{k: geom.get(k) for k in ("baseline_m", "ground_disparity_px", "n_matches", "rotation_deg", "align")}})
        progress(stage="link", done=total, total=total)
        if not any(r["status"] == "ok" for r in pair_rows):
            raise AppError("no_overlap", "No pair of photos could be aligned: " + "; ".join(sorted({r["status"] for r in pair_rows})))
        groups, refused = series.build_trees([len(b) for b in boxes], links)
        trees = series.tree_rows(groups, predictions, boxes, shapes, scores)
        tree_of = {tuple(m): t["tree"] for t in trees for m in t["members"]}
        log.append(f"{len(links)} links between photos, {refused} refused (two boxes of one photo), {len(trees)} trees")
        if any(r["status"] != "ok" for r in pair_rows):
            warnings.append("pairs_skipped")
        if any(t["height_m"] is None for t in trees):
            warnings.append("trees_without_height")
        photos = [{"name": names[k], "preview": f"preview_{k}.jpg", "scale": previews[k], "width": int(shapes[k][1]),
                   "height": int(shapes[k][0]),
                   "boxes": [[round(float(v), 1) for v in boxes[k][b]] + [tree_of[(k, b)]] for b in range(len(boxes[k]))]}
                  for k in range(n)]
        for r in pair_rows:
            r["photo_a"], r["photo_b"] = names[r["a"]], names[r["b"]]
        files = write_series_exports(job_dir, trees, predictions, pair_rows, names, boxes, tree_of)
        for t in trees:
            t.pop("members")
        result = {"job": job, "mode": "series", "model": model_label, "model_key": model_key,
                  "pair_model_sha256_ok": self._pair_hashes.get(model_key) == expected_sha,
                  "align": align, "z0_mode": "zero", "photos": photos, "trees": trees, "pairs": pair_rows,
                  "summary": summary([t["height_m"] for t in trees]) | {"photos": n, "pairs_ok": sum(r["status"] == "ok" for r in pair_rows),
                                                                        "pairs": len(pair_rows)},
                  "warnings": warnings, "files": files, "log": log, "seconds": round(time.time() - t0, 1)}
        (job_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return result
