"""Spatial index of georeferenced frames and selection of overlapping pairs (thesis 5.4.3).

A *frame* is any georeferenced raster: a NEON L1 camera image (DP1.30010.001,
one orthorectified exposure), a NEON L3 1 km mosaic tile (DP3.30010.001) or a
user-supplied UAV ortho frame.  Frames belong to a *group* (flight line); the
pairing strategy decides whether patch B is taken from a different flight
line (``cross_line``, largest cross-track baseline), the same line
(``along_track``, 60 % forward overlap) or any other frame.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RASTER_SUFFIXES = {".tif", ".tiff", ".jp2", ".png", ".jpg"}

# NEON AOP file names: 2019_WOOD_3_483000_5220000_image.tif        (L3 mosaic tile, DP3.30010.001)
#                      C0119_2019-08-11_18826_20151_ort.tif         (L1 frame, DP1.30010.001: camera, date, counters)
#                      NEON_D01_HARV_DP3_722000_4707000_CHM.tif     (L3 canopy height model, DP3.30015.001)
NEON_NAME_RE = re.compile(r"^(?P<year>\d{4})_(?P<site>[A-Z]{4})_(?P<visit>\d+)_(?P<rest>.+?)(_image)?$")
NEON_L1_RE = re.compile(r"^(?P<camera>C\d{4})_(?P<date>\d{4}-\d{2}-\d{2})_(?P<seq>\d+)_(?P<seq2>\d+)_ort$")
MOSAIC_REST_RE = re.compile(r"^\d{6,7}_\d{7}$")
FLIGHTLINE_RE = re.compile(r"(FL\d+|L\d{3,}|line\d+)", re.IGNORECASE)


def parse_neon_l1_name(name: str) -> dict | None:
    m = NEON_L1_RE.match(Path(name).stem)
    if not m:
        return None
    return {"camera": m.group("camera"), "date": m.group("date"), "seq": int(m.group("seq")), "seq2": int(m.group("seq2"))}


def infer_flight_lines(index: pd.DataFrame, gap_factor: float = 1.8) -> pd.DataFrame:
    """Assign flight-line groups to NEON L1 frames from their footprints.

    Frames are ordered by (date, exposure counter); a new line starts when the date changes, the step between
    consecutive footprint centres exceeds ``gap_factor`` x the median step, or the heading reverses.
    Group ids look like ``2019-08-11_L003``; non-L1 rows keep their group.
    """
    df = index.copy()
    parsed = df["name"].map(parse_neon_l1_name)
    is_l1 = parsed.notna()
    if not is_l1.any():
        return df
    meta = pd.DataFrame(list(parsed[is_l1]), index=df.index[is_l1])
    sub = df.loc[is_l1].join(meta).sort_values(["date", "seq"])
    cx = 0.5 * (sub["left"] + sub["right"]).to_numpy()
    cy = 0.5 * (sub["bottom"] + sub["top"]).to_numpy()
    dates = sub["date"].to_numpy()
    steps = np.hypot(np.diff(cx), np.diff(cy))
    typical = float(np.median(steps[steps > 1])) if len(steps) else 0.0
    line_id = 0
    groups = []
    line_sum = None  # running sum of the steps of the current line -> robust heading (footprint centres jitter)
    for i in range(len(sub)):
        new_line = i == 0
        if i > 0:
            vec = np.array([cx[i] - cx[i - 1], cy[i] - cy[i - 1]])
            norm = float(np.hypot(*vec))
            if dates[i] != dates[i - 1] or norm > gap_factor * max(typical, 1.0):
                new_line = True
            elif line_sum is not None and np.hypot(*line_sum) > 1.0 and norm > 1.0:
                line_dir = line_sum / np.hypot(*line_sum)
                along = float(np.dot(vec, line_dir))
                across = float(abs(vec[0] * line_dir[1] - vec[1] * line_dir[0]))
                if along < 0 or across > 1.2 * max(typical, 1.0):  # heading reversed or hopped to another line
                    new_line = True
            line_sum = None if new_line else (vec if line_sum is None else line_sum + vec)
        if new_line:
            line_id += 1
        groups.append(f"{dates[i]}_L{line_id:03d}")
    df.loc[sub.index, "group"] = groups
    df.loc[sub.index, "date"] = sub["date"]
    df.loc[sub.index, "seq"] = sub["seq"]
    return df


def frames_intersecting_tiles(index: pd.DataFrame, geo_indices: Iterable[str], tile_size_m: float = 1000.0, margin_m: float = 50.0) -> pd.DataFrame:
    """Frames whose footprint intersects any of the 1 km tiles (expanded by ``margin_m``)."""
    sel = np.zeros(len(index), dtype=bool)
    for gi in geo_indices:
        e, n = (float(v) for v in str(gi).split("_"))
        x0, y0, x1, y1 = e - margin_m, n - margin_m, e + tile_size_m + margin_m, n + tile_size_m + margin_m
        sel |= ((index["left"] < x1) & (index["right"] > x0) & (index["bottom"] < y1) & (index["top"] > y0)).to_numpy()
    return index[sel]


@dataclass
class FrameInfo:
    path: str
    name: str
    left: float
    bottom: float
    right: float
    top: float
    gsd: float
    epsg: int
    group: str
    nadir_x: float
    nadir_y: float
    width: int
    height: int


def default_group(name: str) -> str:
    """Flight-line id for NEON names; mosaics -> 'mosaic_<year>_<site>_<visit>'; else the stem.

    NEON L1 frames (``C0119_2019-08-11_18826_20151_ort``) get a provisional per-day group; the real flight
    lines are recovered from the footprints by :func:`infer_flight_lines` inside :func:`build_frame_index`.
    """
    stem = Path(name).stem
    l1 = parse_neon_l1_name(stem)
    if l1:
        return f"{l1['date']}_L000"
    m = NEON_NAME_RE.match(stem)
    if m:
        rest = m.group("rest")
        if MOSAIC_REST_RE.match(rest):
            return f"mosaic_{m.group('year')}_{m.group('site')}_{m.group('visit')}"
        fl = FLIGHTLINE_RE.search(rest)
        if fl:
            return f"{m.group('year')}_{m.group('site')}_{fl.group(1)}"
        return f"{m.group('year')}_{m.group('site')}_{rest.split('-')[0]}"
    parts = re.split(r"[-_]", stem)
    return parts[0] if len(parts) > 1 else stem


def raster_info(path: str | Path, group_fn: Callable[[str], str] = default_group) -> FrameInfo:
    import rasterio  # local import: keeps the geometry/model code importable without GDAL

    with rasterio.open(path) as ds:
        b = ds.bounds
        gsd = float(abs(ds.res[0]))
        epsg = ds.crs.to_epsg() if ds.crs else 0
        return FrameInfo(
            path=str(path),
            name=Path(path).name,
            left=float(b.left),
            bottom=float(b.bottom),
            right=float(b.right),
            top=float(b.top),
            gsd=gsd,
            epsg=int(epsg or 0),
            group=group_fn(Path(path).name),
            nadir_x=0.5 * (b.left + b.right),
            nadir_y=0.5 * (b.bottom + b.top),
            width=ds.width,
            height=ds.height,
        )


def iter_rasters(paths_or_dirs: Iterable[str | Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths_or_dirs:
        p = Path(p)
        if p.is_dir():
            out.extend(sorted(q for q in p.rglob("*") if q.suffix.lower() in RASTER_SUFFIXES))
        elif p.exists():
            out.append(p)
    return out


def build_frame_index(
    paths_or_dirs: Iterable[str | Path],
    group_fn: Callable[[str], str] = default_group,
    nadir_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Index all rasters; ``nadir_csv`` (columns name, nadir_x, nadir_y[, group]) overrides the footprint-centre nadir
    with the true camera position, e.g. from the NEON flight trajectory."""
    rows = [asdict(raster_info(p, group_fn)) for p in iter_rasters(paths_or_dirs)]
    if not rows:
        raise FileNotFoundError("no rasters found")
    df = pd.DataFrame(rows)
    if group_fn is default_group:
        df = infer_flight_lines(df)
    if nadir_csv is not None:
        ovr = pd.read_csv(nadir_csv)
        ovr = ovr.set_index("name")
        for col in ("nadir_x", "nadir_y", "group"):
            if col in ovr.columns:
                mapped = df["name"].map(ovr[col])
                df[col] = mapped.where(mapped.notna(), df[col])
    return df


def frames_covering(index: pd.DataFrame, x0: float, y0: float, x1: float, y1: float, margin_m: float = 0.0) -> pd.DataFrame:
    """Frames whose footprint fully contains the box expanded by ``margin_m``."""
    sel = (
        (index["left"] <= x0 - margin_m)
        & (index["right"] >= x1 + margin_m)
        & (index["bottom"] <= y0 - margin_m)
        & (index["top"] >= y1 + margin_m)
    )
    return index[sel]


def _pair_candidates(covering: pd.DataFrame, a: pd.Series, strategy: str) -> pd.DataFrame:
    rest = covering.drop(index=a.name)
    if strategy == "cross_line":
        return rest[rest["group"] != a["group"]]
    if strategy == "along_track":
        return rest[rest["group"] == a["group"]]
    if strategy == "any":
        return rest
    raise ValueError(f"unknown pair strategy {strategy!r}")


def select_pairs(
    covering: pd.DataFrame,
    cx: float,
    cy: float,
    strategy: str = "cross_line",
    k: int = 1,
    min_baseline_m: float = 1.0,
    target_baseline_m: float | None = None,
    n_anchors: int = 1,
) -> list[tuple[pd.Series, pd.Series]]:
    """Up to ``k`` frame pairs for one crown, best first.

    Patch-A frames ("anchors") are the ``n_anchors`` frames whose nadir is closest to the crown; for every anchor the
    candidates under ``strategy`` are ranked by ``|baseline - target_baseline_m|`` (or by descending baseline when no
    target is given); pairs of the nearest anchor come first, so rank 0 is always the :func:`select_pair` pair.
    ``k = 1, n_anchors = 1`` reproduces :func:`select_pair`; larger ``k`` / ``n_anchors`` give the extra views used
    for test-time averaging of several stereo pairs of the same tree.
    """
    if len(covering) < 2 or k < 1:
        return []
    d_a = np.hypot(covering["nadir_x"] - cx, covering["nadir_y"] - cy).to_numpy()
    anchors = covering.iloc[np.argsort(d_a, kind="stable")[: max(1, n_anchors)]]
    scored: list[tuple[float, int, pd.Series, pd.Series]] = []
    for ai, (_, a) in enumerate(anchors.iterrows()):
        cand = _pair_candidates(covering, a, strategy)
        if len(cand) == 0:
            continue
        baseline = np.hypot(cand["nadir_x"] - a["nadir_x"], cand["nadir_y"] - a["nadir_y"]).to_numpy()
        for j in np.flatnonzero(baseline >= min_baseline_m):
            score = abs(float(baseline[j]) - target_baseline_m) if target_baseline_m else -float(baseline[j])
            scored.append((score, ai, a, cand.iloc[int(j)]))
    scored.sort(key=lambda t: (t[1], t[0]))  # nearest anchor first, then closest to the target baseline
    return [(a, b) for _, _, a, b in scored[:k]]


def select_pairs_spread(
    covering: pd.DataFrame,
    cx: float,
    cy: float,
    strategy: str = "cross_line",
    k: int = 3,
    lo: float = 200.0,
    hi: float = 500.0,
    min_baseline_m: float = 1.0,
    target_baseline_m: float | None = 300.0,
    n_anchors: int = 2,
) -> list[tuple[pd.Series, pd.Series]]:
    """Up to ``k`` pairs per crown whose baselines are spread over ``[lo, hi]``.

    Pair 0 is exactly the :func:`select_pair` pair for ``target_baseline_m`` (so datasets stay comparable); the other
    slots are the targets ``linspace(lo, hi, k)`` minus the one pair 0 already covers, filled greedily with the unused
    candidate (nearest anchor first) closest to each target, skipping targets without a candidate inside the range.  Used to train the network on a
    range of baselines instead of a single one.
    """
    if len(covering) < 2 or k < 1:
        return []
    all_pairs = select_pairs(covering, cx, cy, strategy, k=len(covering) * max(1, n_anchors), min_baseline_m=min_baseline_m, target_baseline_m=None, n_anchors=n_anchors)
    if not all_pairs:
        return []
    baselines = np.array([float(np.hypot(b["nadir_x"] - a["nadir_x"], b["nadir_y"] - a["nadir_y"])) for a, b in all_pairs])
    anchor_rank = np.array([0 if a.name == all_pairs[0][0].name else 1 for a, _ in all_pairs])
    used = np.zeros(len(all_pairs), dtype=bool)
    first = select_pair(covering, cx, cy, strategy, min_baseline_m=min_baseline_m, target_baseline_m=target_baseline_m)
    out: list[tuple[pd.Series, pd.Series]] = []
    if first is not None:
        out.append(first)
        for i, (a, b) in enumerate(all_pairs):
            if a.name == first[0].name and b.name == first[1].name:
                used[i] = True
    in_range = (baselines >= lo) & (baselines <= hi)
    targets = list(np.linspace(lo, hi, k))
    if first is not None and len(targets) > 1:  # pair 0 already covers the target nearest to its own baseline
        b0 = float(np.hypot(first[1]["nadir_x"] - first[0]["nadir_x"], first[1]["nadir_y"] - first[0]["nadir_y"]))
        targets.pop(int(np.argmin([abs(t - b0) for t in targets])))
    for target in targets:
        if len(out) >= k:
            break
        cost = np.where(in_range & ~used, np.abs(baselines - target) + 1e-3 * anchor_rank, np.inf)
        j = int(np.argmin(cost))
        if not np.isfinite(cost[j]):
            continue
        used[j] = True
        out.append(all_pairs[j])
    return out


def select_pair(
    covering: pd.DataFrame,
    cx: float,
    cy: float,
    strategy: str = "cross_line",
    min_baseline_m: float = 1.0,
    target_baseline_m: float | None = None,
) -> tuple[pd.Series, pd.Series] | None:
    """Patch-A frame = nadir closest to the tree; patch-B frame = the candidate with the largest baseline under the
    strategy, or the one closest to ``target_baseline_m`` when given (keeps the disparity range inside the patch)."""
    pairs = select_pairs(covering, cx, cy, strategy, k=1, min_baseline_m=min_baseline_m, target_baseline_m=target_baseline_m)
    return pairs[0] if pairs else None
