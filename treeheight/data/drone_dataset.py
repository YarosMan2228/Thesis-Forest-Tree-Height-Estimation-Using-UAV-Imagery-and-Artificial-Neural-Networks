"""Training instances from raw drone flights (Latvian pine / spruce / birch, young trees) for fine-tuning.

Inputs
    frames/     consecutive nadir JPEGs of one flight (EXIF: focal length, DJI RelativeAltitude, GPS)
    labels.csv  one row per measured tree:  frame, x, y, height_m[, x0, y0, x1, y1][, tree_id][, species][, split]
                (x, y = pixel position of the tree top in that frame, e.g. clicked in the demo app's
                "Annotate" tab; a box is taken from the green/DeepForest detector around the click, or the
                optional x0..y1 columns are used)

For every labelled tree the pair (frame, next frame(s)) is formed like in :mod:`treeheight.inference.drone`:
SIFT -> ground disparity + flight direction, baseline from GPS or d0·H/f, patches rotated so the baseline is
+x and scaled so that the crown fits, the B window pre-shifted; the instance stores the *perspective*
calibration (altitude, baseline, effective GSD = H·scale/f) so that ``geometry.model: perspective`` reproduces
the label geometry in Stage 3.  Plots for the split = flights (or the ``plot`` column when given).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..inference.drone import (
    UAV_OFFSET_HEIGHT_M,
    CameraCalibration,
    aligned_crown_bbox,
    detect_crowns_green,
    dominant_translation,
    extract_aligned_patch,
    extract_homography_patch,
    load_rgb,
    read_drone_meta,
    sift_matches,
    solve_pair_geometry,
    solve_pair_geometry_ground,
    undistort_boxes,
)
from ..inference.scale import load_altitude_by_frame
from .dataset import INDEX_COLUMNS
from .instances import Instance, save_instance
from .split import assign_splits


_VALID_SPLITS = {"train", "val", "test"}


def _prepare_label_splits(labels: pd.DataFrame, split_fractions, seed: int) -> tuple[pd.DataFrame, str]:
    """Resolve the split before patch extraction.

    An explicit ``split`` column is the preferred UAV protocol because it lets the
    field/calibration/evaluation partition be frozen before any adaptation.  With
    older label files we preserve the original plot-level deterministic split.
    """
    labels = labels.copy()
    if "split" in labels.columns:
        if labels["split"].isna().any():
            raise ValueError("labels.csv split column contains missing values")
        labels["split"] = labels["split"].astype(str).str.strip().str.lower()
        bad = sorted(set(labels["split"]) - _VALID_SPLITS)
        if bad:
            raise ValueError(f"labels.csv split must be train/val/test; invalid: {bad}")

        if "tree_id" not in labels.columns:
            raise ValueError("explicit labels.csv split requires a non-empty tree_id for every measured tree")
        tree_ids = labels["tree_id"].fillna("").astype(str).str.strip()
        if (tree_ids == "").any():
            raise ValueError("explicit labels.csv split requires a non-empty tree_id for every measured tree")
        plots = labels["plot"].fillna("").astype(str).str.strip()
        if (plots == "").any():
            raise ValueError("explicit labels.csv split requires a non-empty spatial plot/block id for every tree")

        tree_split_counts = labels.groupby(tree_ids)["split"].nunique()
        leaked = tree_split_counts[tree_split_counts > 1]
        if len(leaked):
            raise ValueError(f"tree_id present in several splits: {list(leaked.index)[:10]}")

        plot_split_counts = labels.groupby(plots)["split"].nunique()
        leaked_plots = plot_split_counts[plot_split_counts > 1]
        if len(leaked_plots):
            raise ValueError(
                "plot present in several splits; assign spatially separate plot/block ids before freezing the UAV protocol: "
                f"{list(leaked_plots.index)[:10]}"
            )
        return labels, "labels.split"

    splits = assign_splits(labels["plot"].astype(str).unique(), split_fractions, seed)
    labels["split"] = labels["plot"].astype(str).map(splits)
    return labels, "plot"


def _validate_tree_labels(labels: pd.DataFrame) -> None:
    """Reject labels that cannot be aggregated as one observation per physical tree."""
    heights = pd.to_numeric(labels["height_m"], errors="coerce")
    if not np.isfinite(heights.to_numpy(dtype=float)).all() or (heights <= 0).any():
        raise ValueError("labels.csv height_m must be finite and positive for every tree")
    if "tree_id" not in labels.columns:
        return  # Legacy labels get unique frame-and-click ids during instance creation.

    tree_ids = labels["tree_id"].fillna("").astype(str).str.strip()
    identified = labels.assign(_tree_id=tree_ids, _height=heights).loc[tree_ids.ne("")]
    if identified.empty:
        return
    plot_counts = identified.groupby("_tree_id")["plot"].nunique(dropna=False)
    if (plot_counts > 1).any():
        raise ValueError(f"tree_id belongs to several plots: {list(plot_counts[plot_counts > 1].index)[:10]}")
    height_range = identified.groupby("_tree_id")["_height"].agg(["min", "max"])
    inconsistent = height_range[height_range["max"] - height_range["min"] > 1e-6]
    if not inconsistent.empty:
        raise ValueError(f"inconsistent height_m for tree_id: {list(inconsistent.index)[:10]}")


def _label_pixels(labels: pd.DataFrame, calib: CameraCalibration | None) -> pd.DataFrame:
    """Click (``px``, ``py``) and optional box (``box_x0..box_y1``, NaN when absent) in the pixels the patches are cut
    from: the original frame, or the undistorted frame when a camera calibration is given (journal 370)."""
    out = labels.copy()
    pts = out[["x", "y"]].to_numpy(float)
    out["px"], out["py"] = (calib.undistort_points(pts).T if calib is not None else pts.T)
    for c in ("box_x0", "box_y0", "box_x1", "box_y1"):
        out[c] = np.nan
    if all(c in out.columns for c in ("x0", "y0", "x1", "y1")):
        has = out[["x0", "y0", "x1", "y1"]].apply(pd.to_numeric, errors="coerce").notna().all(axis=1).to_numpy()
        if has.any():
            boxes = out.loc[has, ["x0", "y0", "x1", "y1"]].astype(float)
            if calib is not None:
                boxes = undistort_boxes(boxes, calib)
            out.loc[has, ["box_x0", "box_y0", "box_x1", "box_y1"]] = boxes[["x0", "y0", "x1", "y1"]].to_numpy()
    return out


def _pair_altitude(frame_a: str, frame_b: str, by_frame: dict, altitude_m: float | None) -> tuple[float | None, str]:
    """Flight height of a pair and its scale source (journal 412).  With per-frame heights (drone-scale) the pair takes
    the mean of frames A and B, as the NEON builds do (journal 384); a frame missing from the table takes ``altitude_m``
    when given, otherwise the pair has no height (None).  Without a table the old path applies: ``altitude_m`` or EXIF."""
    if not by_frame:
        return altitude_m, ("flight_arg" if altitude_m else "exif")
    a, b = by_frame.get(frame_a), by_frame.get(frame_b)
    vals = [v[0] if v is not None else altitude_m for v in (a, b)]
    if any(v is None for v in vals):
        return None, ""
    srcs = [v[1] if v is not None else "flight_arg" for v in (a, b)]
    return 0.5 * (vals[0] + vals[1]), (srcs[0] if srcs[0] == srcs[1] else "mixed")


def _box_around_click(img: np.ndarray, x: float, y: float, default_half: int = 40) -> tuple[float, float, float, float]:
    """Crown box for a clicked tree top: the green blob containing the click, else a default square."""
    try:
        boxes = detect_crowns_green(img)
        hit = boxes[(boxes.x0 <= x) & (boxes.x1 >= x) & (boxes.y0 <= y) & (boxes.y1 >= y)]
        if len(hit):
            r = hit.iloc[0]
            return float(r.x0), float(r.y0), float(r.x1), float(r.y1)
    except Exception:
        pass
    return x - default_half, y - default_half, x + default_half, y + default_half


def build_drone_dataset(
    frames_dir: str | Path,
    labels_csv: str | Path,
    out_root: str | Path,
    patch_size: int = 256,
    margin_px: int = 32,
    offset_height_m: float = UAV_OFFSET_HEIGHT_M,
    pair_steps: tuple[int, ...] = (1, 2),
    altitude_m: float | None = None,
    focal_px: float | None = None,
    split_fractions=(0.7, 0.15, 0.15),
    seed: int = 42,
    target_gsd_m: float | None = None,
    align: str = "translation",
    camera: CameraCalibration | str | Path | None = None,
    altitude_by_frame: str | Path | None = None,
    allow_baro: bool = False,
    log=print,
) -> pd.DataFrame:
    """``target_gsd_m`` (optional): resample every patch to at least this ground sampling distance, e.g. 0.10 m of
    the NEON training frames, so that crown sizes in pixels and the disparity per metre of height match the NEON
    model (journal 365); None keeps the native resolution (a patch is only downscaled when its crown does not fit).

    ``align='ground'`` + ``camera`` (chessboard calibration) is the gimbal-less / GPS-less path of journal 370: frames and
    clicks are undistorted, every pair is aligned by its ground homography (camera rotation removed, baseline from the
    translation part) and the B patch is sampled from frame B aligned to the ground of A; the stored perspective
    calibration keeps its form.  ``align='translation'`` is the original path (GPS / dominant SIFT translation)."""
    if align not in ("translation", "ground"):
        raise ValueError(f"align must be 'translation' or 'ground', got {align!r}")
    if target_gsd_m is not None and not (np.isfinite(target_gsd_m) and target_gsd_m > 0):
        raise ValueError("target_gsd_m must be a positive number of metres per pixel")
    frames_dir, out_root = Path(frames_dir), Path(out_root)
    instance_dir = out_root / "instances"
    if (out_root / "index.csv").exists() or (out_root / "meta.json").exists() or (
        instance_dir.exists() and (not instance_dir.is_dir() or any(instance_dir.iterdir()))
    ):
        raise FileExistsError(
            f"UAV dataset already contains generated files at {out_root}; "
            "use a new --out path to preserve the original dataset and frozen zero-shot baseline"
        )
    labels = pd.read_csv(labels_csv)
    files = sorted([p for p in frames_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    order = {p.name: i for i, p in enumerate(files)}
    if "plot" not in labels.columns:
        labels["plot"] = frames_dir.name
    labels, split_source = _prepare_label_splits(labels, split_fractions, seed)
    _validate_tree_labels(labels)
    calib = CameraCalibration.load(camera) if isinstance(camera, (str, Path)) else camera
    by_frame = load_altitude_by_frame(altitude_by_frame, allow_baro=allow_baro) if altitude_by_frame is not None else {}
    labels = _label_pixels(labels, calib)
    instance_dir.mkdir(parents=True, exist_ok=True)
    metas = {p.name: read_drone_meta(p) for p in files}
    images: dict[str, np.ndarray] = {}
    if calib is not None:
        focal_px = focal_px or calib.fx

    def img(name):
        if name not in images:
            im = load_rgb(frames_dir / name)
            images[name] = calib.undistort_image(im) if calib is not None else im
        return images[name]

    rows = []
    pair_rows = []  # per-pair geometry for the audit of the frozen dataset (journal 365)
    n_saved = 0
    inner = patch_size - 2 * margin_px
    for (frame, ), grp in labels.groupby(["frame"]):
        if frame not in order:
            log(f"skip {frame}: not in {frames_dir}")
            continue
        ia = order[frame]
        img_a = img(frame)
        for pair_rank, step in enumerate(pair_steps):
            if ia + step >= len(files):
                continue
            frame_b = files[ia + step].name
            img_b = img(frame_b)
            alt_pair, scale_source = _pair_altitude(frame, frame_b, by_frame, altitude_m)
            if by_frame and alt_pair is None:
                log(f"{frame} -> {frame_b}: no usable flight height (S1/S2 missing or barometer only, D4; no --altitude)")
                pair_rows.append({"frame_a": frame, "frame_b": frame_b, "pair_step": step, "align": align, "skip_reason": "no flight height",
                                  "n_labels": int(len(grp)), "n_saved": 0, "scale_source": ""})
                continue
            try:
                matches = sift_matches(img_a, img_b)
                if align == "ground":
                    geom = solve_pair_geometry_ground(metas[frame], metas[frame_b], matches, alt_pair,
                                                      calib.matrix if calib is not None else None, focal_px,
                                                      image_size=(img_a.shape[1], img_a.shape[0]))
                else:
                    geom = solve_pair_geometry(metas[frame], metas[frame_b], matches, alt_pair, focal_px, None)
            except Exception as e:
                log(f"{frame} -> {frame_b}: geometry failed ({e})")
                pair_rows.append({"frame_a": frame, "frame_b": frame_b, "pair_step": step, "align": align, "skip_reason": str(e),
                                  "n_labels": int(len(grp)), "n_saved": 0})
                continue
            ux, uy = geom.direction_xy
            angle = float(np.arctan2(uy, ux))
            d_pre, shift = geom.window_shift(offset_height_m)  # B window moved by `shift` along -u (raw or ground-aligned frame B)
            n_pair_saved = 0
            min_scale = max(1.0, target_gsd_m * geom.focal_px / geom.altitude_m) if target_gsd_m else 1.0
            for r in grp.itertuples():
                if np.isfinite(r.box_x0):
                    x0, y0, x1, y1 = float(r.box_x0), float(r.box_y0), float(r.box_x1), float(r.box_y1)
                else:
                    x0, y0, x1, y1 = _box_around_click(img_a, float(r.px), float(r.py))
                w, h = x1 - x0, y1 - y0
                scale = max(min_scale, max(w, h) / inner)
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                pa = extract_aligned_patch(img_a, (cx, cy), angle, scale, patch_size)
                if geom.align == "ground":
                    pb = extract_homography_patch(img_b, geom.homography, (cx - ux * shift, cy - uy * shift), angle, scale, patch_size)
                else:
                    pb = extract_aligned_patch(img_b, (cx - ux * shift, cy - uy * shift), angle, scale, patch_size)
                if (pa.max(0) == 0).mean() > 0.2 or (pb.max(0) == 0).mean() > 0.2:  # outside the frame
                    continue
                bbox = aligned_crown_bbox(w, h, scale, patch_size)
                raw_tree_id = getattr(r, "tree_id", "")
                tree_id = str(raw_tree_id).strip() if pd.notna(raw_tree_id) else ""
                if not tree_id:
                    tree_id = f"{frame}_{int(r.x)}_{int(r.y)}"
                inst = Instance(
                    patch_a=torch.from_numpy(pa),
                    patch_b=torch.from_numpy(pb),
                    height_m=float(r.height_m),
                    plot_id=str(r.plot),
                    centroid_utm=(float(metas[frame].lon or 0.0), float(metas[frame].lat or 0.0)),
                    altitude_m=geom.altitude_m,
                    bbox_px=bbox,
                    gsd_m=geom.altitude_m * scale / geom.focal_px,  # effective focal = altitude / gsd
                    baseline_m=geom.baseline_m,
                    baseline_vec_m=(geom.baseline_m, 0.0),
                    disp_offset_px=d_pre / scale,
                    site=str(r.plot),
                    year=0,
                    score=1.0,
                    source_a=frame,
                    source_b=frame_b,
                    orientation=f"rot{np.degrees(angle):.0f}",
                    extra={"tree_id": tree_id, "species": str(getattr(r, "species", "")), "scale": scale, "pair_step": step, "model": "perspective",
                           "align": geom.align, "baseline_source": geom.source, "ground_disparity_px": geom.ground_disparity_px,
                           "ground_homography": list(geom.homography) if geom.homography else None, "click_xy": (float(r.px), float(r.py)),
                           "scale_source": scale_source},
                )
                rel = f"instances/f{ia:06d}/r{r.Index:08d}_p{pair_rank:02d}.pt"
                save_instance(out_root / rel, inst)
                rows.append(
                    {
                        "instance": rel,
                        "split": str(r.split),
                        "plot_id": str(r.plot),
                        "site": str(r.plot),
                        "year": 0,
                        "height_m": float(r.height_m),
                        "altitude_m": geom.altitude_m,
                        "score": 1.0,
                        "baseline_m": geom.baseline_m,
                        "gsd_m": inst.gsd_m,
                        "tree_id": tree_id,
                        "pair_rank": pair_rank,
                    }
                )
                n_saved += 1
                n_pair_saved += 1
            log(f"{frame} -> {frame_b}: B={geom.baseline_m:.2f} m ({geom.source}), d0={geom.ground_disparity_px:.0f} px, {len(grp)} trees")
            if geom.source == "ground_disparity":
                log(f"WARNING {frame} -> {frame_b}: no usable GPS; the baseline comes from the median SIFT displacement, "
                    "which crowns bias upwards (journal 365) - check pairs.csv or pass the baseline explicitly")
            pair_rows.append({
                "frame_a": frame, "frame_b": frame_b, "pair_step": step, "baseline_m": geom.baseline_m, "baseline_source": geom.source,
                "altitude_m": geom.altitude_m, "focal_px": geom.focal_px, "ground_disparity_px": geom.ground_disparity_px,
                "n_matches": geom.n_matches, "angle_deg": float(np.degrees(angle)), "n_labels": int(len(grp)), "n_saved": n_pair_saved,
                "align": geom.align, "n_ground_inliers": geom.n_ground_inliers, "rotation_deg": geom.rotation_deg,
                "normal_tilt_deg": geom.normal_tilt_deg, "baseline_gps_m": geom.baseline_gps_m,
                "homography": " ".join(f"{v:.9g}" for v in geom.homography) if geom.homography else "", "skip_reason": "",
                "scale_source": scale_source, "altitude_a_m": by_frame[frame][0] if frame in by_frame else None,
                "altitude_b_m": by_frame[frame_b][0] if frame_b in by_frame else None,
            })
    index = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    # One physical tree may be labelled in multiple source frames.  A pair-step
    # index repeats for each frame, so assign a unique rank across all saved
    # pairs of the tree before the frozen UAV protocol checks (tree_id, pair_rank).
    if not index.empty:
        index["pair_rank"] = index.groupby("tree_id", sort=False).cumcount().astype(int)
    index.to_csv(out_root / "index.csv", index=False)
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(out_root / "pairs.csv", index=False)
    with open(out_root / "meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "geometry_model": "perspective",
                "offset_height_m": offset_height_m,
                "target_gsd_m": target_gsd_m,
                "pair_steps": list(pair_steps),
                "n": n_saved,
                "split_source": split_source,
                "split_counts": {str(k): int(v) for k, v in index["split"].value_counts().items()},
                "baseline_sources": {str(k): int(v) for k, v in pairs["baseline_source"].value_counts().items()}
                if "baseline_source" in pairs.columns else {},
                "align": align,
                "camera": None if calib is None else {k: getattr(calib, k) for k in ("width", "height", "fx", "fy", "cx", "cy", "dist", "rms_px")},
                "n_pairs_skipped": int((pairs["skip_reason"].fillna("") != "").sum()) if "skip_reason" in pairs.columns else 0,
                "altitude_source": "by_frame" if by_frame else ("arg" if altitude_m else "exif"),
                "altitude_by_frame": str(altitude_by_frame) if altitude_by_frame is not None else None,
                "scale_sources": {str(k): int(v) for k, v in pairs.loc[pairs["skip_reason"].fillna("") == "", "scale_source"].value_counts().items()}
                if "scale_source" in pairs.columns and "skip_reason" in pairs.columns else {},
            },
            f,
            indent=2,
        )
    log(f"saved {n_saved} instances -> {out_root}")
    return index
