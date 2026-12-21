"""Validation / test evaluation of the height pipeline (thesis chapter 7)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .amp import amp_settings

from ..config import Config
from ..data import PairDataset, make_loader
from ..data.dataset import batch_to_device
from ..geometry import ScaleCalibration
from ..losses import JointLoss, build_criterion
from ..utils.seed import resolve_device
from .checkpoint import model_from_checkpoint
from .metrics import regression_metrics


def _model_kwargs(model, batch: dict) -> dict:
    """Hybrid models take the batch (per-pair calibration for the disparity initialisation); others do not."""
    return {"batch": batch} if getattr(model, "kind", "") == "hybrid" else {}


@torch.no_grad()
def evaluate_split(model, loader, criterion, device, amp: bool = True, max_batches: int = 0, iters: tuple[int, int] | None = None,
                   branches: bool = False):
    """Run the model over a loader -> (metrics dict, per-instance predictions DataFrame).

    ``branches=True`` adds the hybrid's per-pair branch outputs (``h_stereo``, ``h_app`` and the gate weight ``alpha``)
    that the UAV Method 4 calibration needs (journal 365)."""
    import time

    model.eval()
    use_amp, amp_dtype = amp_settings(device, bool(amp))
    rows = []
    loss_sums: dict[str, float] = {}
    n_batches = 0
    t0 = time.time()
    for it, batch in enumerate(loader):
        if max_batches and it >= max_batches:
            break
        batch = batch_to_device(batch, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            kwargs = {} if iters is None else {"iters_flow": iters[0], "iters_disp": iters[1]}
            kwargs.update(_model_kwargs(model, batch))
            out = model(batch["patch_a"], batch["patch_b"], **kwargs)
        _, comps = criterion(out, batch)
        for k in ("total", "height", "flow", "disp_photo", "dense"):
            loss_sums[k] = loss_sums.get(k, 0.0) + float(comps[k])
        n_batches += 1
        h = comps["h_pred"].float().cpu().numpy()
        z1 = comps["z1"].float().cpu().numpy()
        z0 = comps["z0"].float().cpu().numpy()
        t = batch["height_m"].float().cpu().numpy()
        sig = comps["sigma_m"].float().cpu().numpy() if "sigma_m" in comps else None  # A4 per-tree confidence
        br = None
        if branches and "h_stereo" in comps and "h_app" in comps and out.get("fuse") is not None:
            h_st_t, h_app_t = comps["h_stereo"].float(), comps["h_app"].float()
            _, alpha_t = out["fuse"](h_st_t, h_app_t, out["app_feat"].float())
            br = {"h_stereo": h_st_t.cpu().numpy(), "h_app": h_app_t.cpu().numpy(), "alpha": alpha_t.float().cpu().numpy()}
        for i in range(len(h)):
            row = {
                "instance": batch.get("instance", [""] * len(h))[i],
                "plot_id": batch["plot_id"][i],
                "site": batch["site"][i],
                "height_m": float(t[i]),
                "height_pred_m": float(h[i]),
                "z1": float(z1[i]),
                "z0": float(z0[i]),
            }
            if "tree_id" in batch:
                row["tree_id"] = batch["tree_id"][i]
            if "pair_rank" in batch:
                row["pair_rank"] = int(batch["pair_rank"][i])
            if sig is not None:
                row["sigma_m"] = float(sig[i])
            if br is not None:
                row.update({k: float(v[i]) for k, v in br.items()})
            rows.append(row)
    preds = pd.DataFrame(rows)
    metrics = regression_metrics(preds["height_pred_m"], preds["height_m"]) if len(preds) else regression_metrics([], [])
    for k, v in loss_sums.items():
        metrics[f"loss_{k}"] = v / max(n_batches, 1)
    metrics["ms_per_tree"] = 1000.0 * (time.time() - t0) / max(len(preds), 1)  # includes data loading
    return metrics, preds


def aggregate_tree_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    """Average multiple pair predictions of one physical tree for primary UAV metrics.

    Pair rows remain useful diagnostics, but they are not independent observations.
    The frozen UAV protocol therefore evaluates one row per ``tree_id``.
    """
    if "tree_id" not in preds.columns:
        raise ValueError("tree-level aggregation requires tree_id in predictions")
    if preds["tree_id"].isna().any() or (preds["tree_id"].astype(str).str.strip() == "").any():
        raise ValueError("tree-level aggregation requires a non-empty tree_id for every prediction")

    rows = []
    for tree_id, sub in preds.groupby("tree_id", sort=False):
        heights = sub["height_m"].to_numpy(float)
        if not np.allclose(heights, heights[0], rtol=0.0, atol=1e-6):
            raise ValueError(f"inconsistent height_m for tree_id={tree_id}")
        row = {
            "tree_id": str(tree_id),
            "height_m": float(heights[0]),
            "height_pred_m": float(sub["height_pred_m"].mean()),
            "n_pairs": int(len(sub)),
        }
        for key in ("plot_id", "site"):
            if key in sub.columns:
                values = sub[key].dropna().astype(str).unique()
                if len(values) != 1:
                    raise ValueError(f"inconsistent {key} for tree_id={tree_id}")
                row[key] = values[0]
        rows.append(row)
    return pd.DataFrame(rows)


Z0_MODES = ("ring_median", "ring_percentile", "zero")


def _load_drone_eval_protocol(data_root: str | Path, split: str, z0_mode: str = "ring_median") -> tuple[Path, pd.DataFrame, dict, list[str]]:
    """Validate the frozen UAV dataset and derive safe perspective fallbacks.

    The saved instances carry per-pair geometry, but the checkpoint still needs a
    perspective calibration while it is rebuilt.  Median dataset geometry is used
    only as a fallback; batch values remain authoritative during hybrid inference.
    ``z0_mode`` is ``ring_median`` in the frozen protocol; ``ring_percentile`` and ``zero`` are the ground variants
    the author added for the OFO check (journal 455), always reported next to the frozen result.
    """
    if z0_mode not in Z0_MODES:
        raise ValueError(f"z0_mode must be one of {Z0_MODES}, got {z0_mode!r}")
    root = Path(data_root)
    meta_path = root / "meta.json"
    index_path = root / "index.csv"
    if not meta_path.exists() or not index_path.exists():
        raise FileNotFoundError(f"UAV evaluation requires {meta_path} and {index_path}")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("geometry_model") != "perspective":
        raise ValueError("UAV zero-shot evaluation requires meta.json geometry_model=perspective")

    index = pd.read_csv(index_path)
    required = {"instance", "split", "tree_id", "pair_rank", "plot_id", "site", "altitude_m", "baseline_m", "gsd_m", "height_m"}
    missing = sorted(required - set(index.columns))
    if missing:
        raise ValueError(f"UAV index.csv is missing required columns: {missing}; rebuild with build-drone-dataset")
    selected = index[index["split"].astype(str) == str(split)].copy()
    if selected.empty:
        raise ValueError(f"UAV split {split!r} has no instances")
    ids = selected["tree_id"].fillna("").astype(str).str.strip()
    if (ids == "").any():
        raise ValueError("UAV zero-shot evaluation requires a non-empty tree_id for every pair")
    if selected["pair_rank"].isna().any():
        raise ValueError("UAV zero-shot evaluation requires pair_rank for every pair")
    if selected.assign(tree_id=ids).duplicated(["tree_id", "pair_rank"]).any():
        raise ValueError("UAV split contains duplicate (tree_id, pair_rank) rows")
    leakage = index.assign(tree_id=index["tree_id"].fillna("").astype(str).str.strip()).groupby("tree_id")["split"].nunique()
    if len(leakage[leakage > 1]):
        raise ValueError("UAV tree_id appears in more than one split")
    plot_leakage = index.assign(plot_id=index["plot_id"].fillna("").astype(str).str.strip()).groupby("plot_id")["split"].nunique()
    if len(plot_leakage[plot_leakage > 1]):
        raise ValueError("UAV plot_id appears in more than one split")
    if selected["plot_id"].fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("UAV zero-shot evaluation requires a non-empty plot_id for every pair")

    for key in ("altitude_m", "baseline_m", "gsd_m", "height_m"):
        values = pd.to_numeric(selected[key], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all() or (values <= 0).any():
            raise ValueError(f"UAV {key} must be finite and positive for every pair")
    offset_height = float(meta.get("offset_height_m", 0.0))
    if not np.isfinite(offset_height) or offset_height <= 0:
        raise ValueError("UAV meta.json requires a positive offset_height_m")

    overrides = [
        "geometry.model=perspective",
        f"geometry.altitude_m={float(selected['altitude_m'].median())}",
        f"geometry.baseline_m={float(selected['baseline_m'].median())}",
        f"geometry.gsd_m={float(selected['gsd_m'].median())}",
        f"geometry.offset_height_m={offset_height}",
        "geometry.z1_region=bbox",
        f"geometry.z0_mode={z0_mode}",
    ]
    return root, selected, meta, overrides


def per_group_metrics(preds: pd.DataFrame, key: str) -> pd.DataFrame:
    rows = []
    for g, sub in preds.groupby(key):
        m = regression_metrics(sub["height_pred_m"], sub["height_m"])
        m[key] = g
        rows.append(m)
    return pd.DataFrame(rows)


def evaluate_drone_checkpoint(
    checkpoint: str | Path,
    data_root: str | Path = "data/drone_lv",
    split: str = "test",
    out_dir: str | Path | None = None,
    device: str = "auto",
    max_batches: int = 0,
    batch_size: int | None = None,
    make_plots: bool = True,
    z0_mode: str = "ring_median",
) -> tuple[dict, pd.DataFrame]:
    """Frozen UAV zero-shot evaluation with perspective geometry and tree-level metrics (``z0_mode``: see
    :func:`_load_drone_eval_protocol`)."""
    root, selected, meta, overrides = _load_drone_eval_protocol(data_root, split, z0_mode)
    if out_dir is not None:
        output = Path(out_dir)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError(
                f"Frozen UAV zero-shot output already exists at {output}; "
                "use a new --out path to preserve the original baseline"
            )
    dev = resolve_device(device)
    model, cfg, _ = model_from_checkpoint(checkpoint, dev, overrides)
    cfg.data.root = str(root)
    cfg.data.index_csv = "index.csv"
    cfg.data.augment = False
    calib = ScaleCalibration.from_config(cfg.geometry)
    criterion = build_criterion(cfg, calib)
    ds = PairDataset(root, "index.csv", split, augment=False)
    loader = make_loader(ds, batch_size or cfg.train.batch_size, shuffle=False, num_workers=0)
    pair_metrics, pair_preds = evaluate_split(model, loader, criterion, dev, cfg.train.amp, max_batches, branches=True)
    tree_preds = aggregate_tree_predictions(pair_preds)
    tree_metrics = regression_metrics(tree_preds["height_pred_m"], tree_preds["height_m"])
    tree_metrics.update(
        {
            "split": split,
            "checkpoint": str(checkpoint),
            "n_trees": int(len(tree_preds)),
            "n_pairs": int(len(pair_preds)),
            "aggregation": "mean_by_tree_id",
            "geometry_model": "perspective",
            "z0_mode": z0_mode,
        }
    )
    pair_metrics.update({"split": split, "checkpoint": str(checkpoint), "n_pairs": int(len(pair_preds))})

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        from ..utils.provenance import write_run_meta

        write_run_meta(
            out,
            cfg,
            dev,
            precision=("amp" if cfg.train.amp else "fp32"),
            extra={
                "kind": "evaluate_drone_zero_shot",
                "split": split,
                "z0_mode": z0_mode,
                "checkpoint": str(checkpoint),
                "aggregation": "mean_by_tree_id",
                "dataset_meta": meta,
            },
        )
        pair_preds.to_csv(out / f"{split}_pair_predictions.csv", index=False)
        tree_preds.to_csv(out / f"{split}_predictions.csv", index=False)
        report = {
            "overall": tree_metrics,
            "pair_level_diagnostic": pair_metrics,
            "protocol": {
                "primary_unit": "tree_id",
                "pair_aggregation": "mean",
                "dataset_root": str(root),
                "n_index_pairs_in_split": int(len(selected)),
            },
        }
        if len(tree_preds):
            report["per_site"] = per_group_metrics(tree_preds, "site").to_dict(orient="records")
            report["per_plot"] = per_group_metrics(tree_preds, "plot_id").to_dict(orient="records")
            bins = pd.cut(tree_preds["height_m"], bins=[0, 5, 10, 15, 20, 30, 100], include_lowest=True).astype(str)
            report["per_height_bin"] = per_group_metrics(tree_preds.assign(height_bin=bins), "height_bin").to_dict(orient="records")
        with open(out / f"{split}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=float)
        if make_plots and len(tree_preds):
            from ..utils.viz import plot_evaluation

            plot_evaluation(tree_preds, out, prefix=split)
    return tree_metrics, tree_preds


def evaluate_checkpoint(
    checkpoint: str | Path,
    split: str = "test",
    out_dir: str | Path | None = None,
    overrides: list[str] | None = None,
    device: str = "auto",
    max_batches: int = 0,
    batch_size: int | None = None,
    make_plots: bool = True,
) -> tuple[dict, pd.DataFrame]:
    dev = resolve_device(device)
    model, cfg, _ = model_from_checkpoint(checkpoint, dev, overrides)
    calib = ScaleCalibration.from_config(cfg.geometry)
    criterion = build_criterion(cfg, calib)
    ds = PairDataset(cfg.data.root, cfg.data.index_csv, split, augment=False,
                     texture_fixed=float(getattr(cfg.data, "texture_eval_factor", 1.0) or 1.0))
    loader = make_loader(ds, batch_size or cfg.train.batch_size, shuffle=False, num_workers=0)
    metrics, preds = evaluate_split(model, loader, criterion, dev, cfg.train.amp, max_batches)
    metrics["split"] = split
    metrics["checkpoint"] = str(checkpoint)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        from ..utils.provenance import write_run_meta  # audit 15.09 (journal 213)
        write_run_meta(out_dir, cfg, dev, precision=("amp" if cfg.train.amp else "fp32"),
                       extra={"kind": "evaluate", "split": split, "checkpoint": str(checkpoint)})
        preds.to_csv(out_dir / f"{split}_predictions.csv", index=False)
        report = {"overall": metrics}
        if len(preds):
            report["per_site"] = per_group_metrics(preds, "site").to_dict(orient="records")
            report["per_plot"] = per_group_metrics(preds, "plot_id").to_dict(orient="records")
            bins = pd.cut(preds["height_m"], bins=[0, 5, 10, 15, 20, 30, 100], include_lowest=True).astype(str)
            report["per_height_bin"] = per_group_metrics(preds.assign(height_bin=bins), "height_bin").to_dict(orient="records")
        with open(out_dir / f"{split}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=float)
        if make_plots and len(preds):
            from ..utils.viz import plot_evaluation

            plot_evaluation(preds, out_dir, prefix=split)
    return metrics, preds
