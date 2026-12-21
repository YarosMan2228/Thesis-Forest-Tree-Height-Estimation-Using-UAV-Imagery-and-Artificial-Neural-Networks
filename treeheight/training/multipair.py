"""Test-time averaging over several stereo pairs of the same tree (thesis 7.x, "multi-pair inference").

The dataset stores one pair per crown (frame A = nearest nadir, frame B = the cross-line frame closest to the target
baseline).  NEON L1 flights overlap so much that a crown is usually seen in 5-10 frames; predicting the height from
several pairs and taking the mean / median is a cheap way to reduce the per-pair noise without retraining.

This module re-selects up to ``k`` pairs for every tree of a split (same crown rows, same frames, same patch code as
the dataset build), runs a trained checkpoint on all of them and reports the metrics of the single best pair
(rank 0 = the dataset pair), of the mean and of the median over the first ``K`` pairs for K = 1..k.  The per-pair
predictions are kept, so the error as a function of the baseline comes for free.
"""
from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .amp import amp_settings
from tqdm import tqdm

from ..data.build import make_instance
from ..data.crowns import crown_centroids, filter_crowns, load_crowns_csv
from ..data.dataset import batch_to_device, collate_pairs, instance_to_sample
from ..data.frames import build_frame_index, default_group, frames_covering, select_pairs
from ..data.instances import load_instance
from ..data.patches import close_raster_cache
from ..geometry import ScaleCalibration
from ..losses import build_criterion
from ..utils.seed import resolve_device
from .checkpoint import model_from_checkpoint
from .evaluate import per_group_metrics
from .metrics import regression_metrics

BASELINE_BINS = [0, 200, 250, 300, 350, 400, 450, 600]
HEIGHT_BINS = [0, 5, 10, 15, 20, 30, 100]


def _tree_key(site: str, cx: float, cy: float) -> tuple[str, int, int]:
    return str(site), int(round(cx * 100)), int(round(cy * 100))


def _match_crowns(index: pd.DataFrame, root: Path, crown_csvs: Iterable[str | Path], data_cfg, log=print) -> pd.DataFrame:
    """Crown rows (with x0..y1, cx, cy, height_m, ...) of the trees listed in ``index``; the link is the crown
    centroid stored in every instance file."""
    tiles = sorted(index["plot_id"].astype(str).unique())
    dfs = []
    for csv in crown_csvs:
        df = load_crowns_csv(csv, geo_indices=tiles)
        if len(df) == 0:
            continue
        df, _ = filter_crowns(df, data_cfg.min_score, data_cfg.min_height_m, data_cfg.max_height_m)
        dfs.append(df)
    crowns = crown_centroids(pd.concat(dfs, ignore_index=True))
    by_key: dict[tuple, pd.Series] = {}
    for c in crowns.itertuples():
        by_key.setdefault(_tree_key(c.site, c.cx, c.cy), c)
    log(f"crowns on {len(tiles)} tiles: {len(by_key)}")
    rows = []
    missing = 0
    for r in tqdm(index.itertuples(), total=len(index), desc="match", leave=False):
        inst = load_instance(root / r.instance)
        key = _tree_key(inst.site, *inst.centroid_utm)
        c = by_key.get(key)
        if c is None:
            missing += 1
            continue
        rows.append(
            {
                "instance": r.instance,
                "plot_id": str(r.plot_id),
                "site": str(inst.site),
                "year": int(inst.year),
                "x0": float(c.x0),
                "y0": float(c.y0),
                "x1": float(c.x1),
                "y1": float(c.y1),
                "cx": float(inst.centroid_utm[0]),
                "cy": float(inst.centroid_utm[1]),
                "height_m": float(inst.height_m),
                "score": float(inst.score),
                "tile": str(c.tile),
                "area_m2": float(c.area_m2),
                "altitude_m": float(inst.altitude_m),
                "source_a": inst.source_a,
                "source_b": inst.source_b,
            }
        )
    if missing:
        log(f"warning: {missing} instances without a matching crown row (skipped)")
    return pd.DataFrame(rows)


def aggregate_pairs(pairs: pd.DataFrame, k: int, baseline_window: tuple[float, float] | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Per-tree table with single / mean_K / median_K columns and the metric rows for every K.

    ``single`` is the rank-0 (dataset) pair.  With ``baseline_window`` only pairs whose baseline lies inside
    ``[lo, hi]`` enter the mean / median (the network is calibrated around the training target baseline: very short
    baselines over-estimate, very long ones under-estimate); a tree without any pair in the window keeps its
    rank-0 prediction."""
    pairs = pairs.sort_values(["instance", "rank"])
    g = pairs.groupby("instance")
    trees = g.first()[["plot_id", "site", "height_m"]].copy()
    trees["n_pairs"] = g.size()
    trees["single"] = g["height_pred_m"].first()
    usable = pairs
    if baseline_window is not None:
        lo, hi = baseline_window
        usable = pairs[(pairs["baseline_m"] >= lo) & (pairs["baseline_m"] <= hi)]
    trees["n_used"] = usable.groupby("instance").size().reindex(trees.index).fillna(0).astype(int)
    metrics = []
    has_sigma = "sigma_m" in usable.columns and usable["sigma_m"].notna().all()
    aggs = ("mean", "median", "wmean") if has_sigma else ("mean", "median")
    for K in range(1, k + 1):
        top = usable[usable["rank"] < K]
        head = top.groupby("instance")["height_pred_m"]
        trees[f"mean_{K}"] = head.mean().reindex(trees.index).fillna(trees["single"])
        trees[f"median_{K}"] = head.median().reindex(trees.index).fillna(trees["single"])
        if has_sigma:  # A4: inverse-variance weighting by the per-pair MoL confidence, w = 1 / sigma^2
            w = 1.0 / top["sigma_m"].clip(lower=1e-3) ** 2
            num = (top["height_pred_m"] * w).groupby(top["instance"]).sum()
            den = w.groupby(top["instance"]).sum()
            trees[f"wmean_{K}"] = (num / den).reindex(trees.index).fillna(trees["single"])
        for agg in aggs:
            col = f"{agg}_{K}"
            m = regression_metrics(trees[col], trees["height_m"])
            m.update({"K": K, "agg": agg, "site": "all", "n": int(len(trees))})
            metrics.append(m)
            for site, sub in trees.groupby("site"):
                ms = regression_metrics(sub[col], sub["height_m"])
                ms.update({"K": K, "agg": agg, "site": str(site), "n": int(len(sub))})
                metrics.append(ms)
    return trees.reset_index(), metrics


def _baseline_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Bias / RMSE of single-pair predictions by baseline bin x height bin."""
    df = pairs.assign(
        err=pairs["height_pred_m"] - pairs["height_m"],
        baseline_bin=pd.cut(pairs["baseline_m"], BASELINE_BINS).astype(str),
        height_bin=pd.cut(pairs["height_m"], HEIGHT_BINS, include_lowest=True).astype(str),
    )
    rows = []
    for (bb, hb), sub in df.groupby(["baseline_bin", "height_bin"]):
        rows.append(
            {
                "baseline_bin": bb,
                "height_bin": hb,
                "n": int(len(sub)),
                "baseline_mean_m": float(sub["baseline_m"].mean()),
                "bias_m": float(sub["err"].mean()),
                "rmse_m": float(np.sqrt((sub["err"] ** 2).mean())),
                "mae_m": float(sub["err"].abs().mean()),
            }
        )
    return pd.DataFrame(rows)


def pair_rows(metas: list[dict], h_pred, sigma=None, comps: dict | None = None) -> list[dict]:
    """One output row per pair; for a hybrid also the two branch heights, so that a constant fusion weight can be
    re-applied offline (brief 25.09, B.2: alpha* against the gate on the HARV-BONA multi-pair test)."""
    comps = comps or {}
    hs = comps["h_stereo"].float().cpu().numpy() if "h_stereo" in comps else None
    ha = comps["h_app"].float().cpu().numpy() if "h_app" in comps else None
    out = []
    for j, (meta, hp) in enumerate(zip(metas, h_pred)):
        row = {**meta, "height_pred_m": float(hp)}
        if sigma is not None:
            row["sigma_m"] = float(sigma[j])
        if hs is not None and ha is not None:
            row["h_stereo_m"] = float(hs[j])
            row["h_app_m"] = float(ha[j])
        out.append(row)
    return out


def _model_kwargs(model, batch: dict) -> dict:
    """Hybrid models take the batch (per-pair calibration for the disparity initialisation); others do not."""
    return {"batch": batch} if getattr(model, "kind", "") == "hybrid" else {}


@torch.no_grad()
def evaluate_multipair(
    checkpoint: str | Path,
    crown_csvs: Iterable[str | Path],
    frame_sources: Iterable[str | Path],
    out_dir: str | Path,
    k: int = 5,
    n_anchors: int = 1,
    split: str = "test",
    overrides: list[str] | None = None,
    device: str = "auto",
    batch_size: int = 16,
    limit: int = 0,
    altitude_by_site: dict[str, float] | None = None,
    nadir_csv: str | Path | None = None,
    baseline_window: tuple[float, float] | None = None,
    log=print,
) -> dict:
    dev = resolve_device(device)
    model, cfg, _ = model_from_checkpoint(checkpoint, dev, overrides)
    model.eval()
    calib = ScaleCalibration.from_config(cfg.geometry)
    criterion = build_criterion(cfg, calib)
    use_amp, amp_dtype = amp_settings(dev, bool(cfg.train.amp))
    root = Path(cfg.data.root)
    index = pd.read_csv(root / cfg.data.index_csv)
    index = index[index["split"] == split].reset_index(drop=True)
    if limit:
        index = index.head(limit)
    log(f"{split}: {len(index)} trees from {root}")

    frames = build_frame_index(frame_sources, default_group, nadir_csv=nadir_csv)
    gsd = float(frames["gsd"].median())
    size = int(cfg.data.patch_size)
    half_m = size / 2.0 * gsd
    target = getattr(cfg.data, "target_baseline_m", 0.0) or None
    log(f"frames: {len(frames)} (gsd {gsd} m), pairs per tree: {k}, anchors: {n_anchors}, target baseline: {target}")

    trees = _match_crowns(index, root, crown_csvs, cfg.data, log)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    pending: list[tuple[dict, dict]] = []  # (sample, meta)
    stats = {"trees": int(len(trees)), "no_pairs": 0, "edge": 0, "bad_pixels": 0, "pairs": 0, "rank0_same_as_dataset": 0}
    t0 = time.time()

    def flush():
        if not pending:
            return
        batch = collate_pairs([s for s, _ in pending])
        batch = batch_to_device(batch, dev)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            out = model(batch["patch_a"], batch["patch_b"], **_model_kwargs(model, batch))
        _, comps = criterion(out, batch)
        h = comps["h_pred"].float().cpu().numpy()
        sig = comps["sigma_m"].float().cpu().numpy() if "sigma_m" in comps else None  # A4 per-pair confidence
        rows.extend(pair_rows([m for _, m in pending], h, sig, comps))
        pending.clear()

    for r in tqdm(trees.itertuples(), total=len(trees), desc="trees"):
        covering = frames_covering(frames, r.x0, r.y0, r.x1, r.y1, margin_m=half_m)
        pairs = select_pairs(covering, r.cx, r.cy, cfg.data.pair_strategy, k=k, target_baseline_m=target, n_anchors=n_anchors)
        if not pairs:
            stats["no_pairs"] += 1
            continue
        if pairs[0][0]["name"] == r.source_a and pairs[0][1]["name"] == r.source_b:
            stats["rank0_same_as_dataset"] += 1
        rank = 0
        for fa, fb in pairs:
            inst, reason = make_instance(fa, fb, r, r.plot_id, cfg.data, cfg.geometry, gsd, size, float(r.altitude_m))
            if inst is None:
                stats[reason] += 1
                continue
            meta = {
                "instance": r.instance,
                "plot_id": r.plot_id,
                "site": r.site,
                "height_m": float(r.height_m),
                "rank": rank,
                "source_a": inst.source_a,
                "source_b": inst.source_b,
                "baseline_m": float(inst.baseline_m),
                "disp_offset_px": float(inst.disp_offset_px),
            }
            pending.append((instance_to_sample(inst), meta))
            stats["pairs"] += 1
            rank += 1
            if len(pending) >= batch_size:
                flush()
    flush()
    close_raster_cache()
    stats["seconds"] = time.time() - t0

    pairs_df = pd.DataFrame(rows)
    pairs_df.to_csv(out_dir / f"{split}_pairs.csv", index=False)
    report = summarize_pairs(pairs_df, out_dir, split, k, baseline_window, log)
    report.update({"checkpoint": str(checkpoint), "n_anchors": n_anchors, "stats": stats})
    with open(out_dir / f"{split}_multipair.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)
    return report


def summarize_pairs(pairs_df: pd.DataFrame, out_dir: str | Path, split: str, k: int, baseline_window=None, log=print) -> dict:
    """Aggregate a ``<split>_pairs.csv`` table (re-usable without re-running the network) into the per-tree table,
    the K x {mean, median} x site summary and the error-by-baseline table."""
    out_dir = Path(out_dir)
    trees_df, metrics = aggregate_pairs(pairs_df, k, baseline_window)
    trees_df.to_csv(out_dir / f"{split}_trees.csv", index=False)
    summary = pd.DataFrame(metrics)
    summary["baseline_window"] = "" if baseline_window is None else f"{baseline_window[0]:g}-{baseline_window[1]:g}"
    summary.to_csv(out_dir / f"{split}_summary.csv", index=False)
    baseline_tab = _baseline_table(pairs_df)
    baseline_tab.to_csv(out_dir / f"{split}_by_baseline.csv", index=False)
    cols = ["K", "agg", "site", "n", "rmse", "mae", "bias", "r2", "within_2m"]
    log(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return {
        "split": split,
        "k": k,
        "baseline_window": baseline_window,
        "pairs_per_tree": trees_df["n_pairs"].value_counts().sort_index().to_dict(),
        "pairs_used_per_tree": trees_df["n_used"].value_counts().sort_index().to_dict(),
        "summary": metrics,
        "by_baseline": baseline_tab.to_dict(orient="records"),
        "per_plot_single": per_group_metrics(trees_df.rename(columns={"single": "height_pred_m"}), "plot_id").to_dict(orient="records"),
    }
