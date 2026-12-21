"""Metrics and the decision rule of the OFO check (journal 451), from evaluate-drone outputs.

    .venv/Scripts/python scripts/ofo/compare.py --split test --eval runs/ofo_t2_<plot> ... --prep data/ofo/<mission>_<plot> ...
        --out <new folder> [--baseline-index data/neon_multi5_render/index.csv]

R0 (report): tree-level RMSE, bias, slope, share within 2 m and n of T2's fused height, with 95 % intervals from
    10 000 bootstrap resamples of trees (and, descriptively, of plots).
R1 (decision): does the stereo signal help on real drone photos?  dRMSE = RMSE(T2's appearance branch h_app) -
    RMSE(T2's fused height) on the same trees, paired bootstrap of trees (10 000), 95 % interval, threshold 0.03 m:
    better if dRMSE > 0.03 and the interval is above 0; worse if dRMSE < -0.03 and the interval is below 0; otherwise
    no difference.
Rv (journal 455, with --primary-eval): a ground variant (z0 zero or ring_percentile) against the frozen ring_median
    result on the same trees: dRMSE = RMSE(primary) - RMSE(variant), the same paired bootstrap and 0.03 m rule.
Descriptive: the constant = mean of the training labels (when --baseline-index is given) and OFO's photogrammetric CHM
    (the highest cell in the tree's box, from labels_detail.csv of the preparation) against the field height.
A tree's height is the mean over its pairs, as evaluate-drone does; the branch heights are averaged the same way.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLD_M = 0.03
N_BOOT = 10_000
SEED = 451


def metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    e = np.asarray(pred, float) - np.asarray(true, float)
    slope = float(np.polyfit(true, pred, 1)[0]) if len(e) > 2 and np.ptp(true) > 0 else float("nan")
    return {"n": int(len(e)), "rmse": float(np.sqrt(np.mean(e ** 2))), "bias": float(np.mean(e)), "mae": float(np.mean(np.abs(e))),
            "within_2m": float(np.mean(np.abs(e) <= 2.0)), "slope": slope}


def boot_indices(n: int, n_boot: int = N_BOOT, seed: int = SEED, chunk: int = 1000):
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        yield rng.integers(0, n, size=(k, n))
        done += k


def rmse_rows(err: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(err[idx] ** 2, axis=1))


def interval(values: np.ndarray) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def bootstrap_trees(pred: np.ndarray, true: np.ndarray, n_boot: int = N_BOOT) -> dict:
    """95 % intervals of RMSE, bias and share within 2 m from resampled trees."""
    e = np.asarray(pred, float) - np.asarray(true, float)
    r, b, w = [], [], []
    for idx in boot_indices(len(e), n_boot):
        r.append(rmse_rows(e, idx))
        b.append(e[idx].mean(axis=1))
        w.append((np.abs(e[idx]) <= 2.0).mean(axis=1))
    return {"rmse": interval(np.concatenate(r)), "bias": interval(np.concatenate(b)), "within_2m": interval(np.concatenate(w))}


def bootstrap_plots(pred: np.ndarray, true: np.ndarray, plots: np.ndarray, n_boot: int = N_BOOT) -> list[float]:
    """95 % interval of RMSE from resampled plots (trees of a plot stay together)."""
    e = np.asarray(pred, float) - np.asarray(true, float)
    ids = pd.Series(plots).astype(str).to_numpy()
    uniq = np.unique(ids)
    sq = np.array([np.sum(e[ids == p] ** 2) for p in uniq])
    cnt = np.array([np.sum(ids == p) for p in uniq])
    out = []
    for idx in boot_indices(len(uniq), n_boot):
        out.append(np.sqrt(sq[idx].sum(axis=1) / cnt[idx].sum(axis=1)))
    return interval(np.concatenate(out))


def paired_decision(pred_a: np.ndarray, pred_b: np.ndarray, true: np.ndarray, threshold: float = THRESHOLD_M,
                    n_boot: int = N_BOOT) -> dict:
    """dRMSE = RMSE(a) - RMSE(b) (positive: b is more accurate), paired bootstrap of trees, the rule of journal 451."""
    ea = np.asarray(pred_a, float) - np.asarray(true, float)
    eb = np.asarray(pred_b, float) - np.asarray(true, float)
    d = float(np.sqrt(np.mean(ea ** 2)) - np.sqrt(np.mean(eb ** 2)))
    boots = np.concatenate([rmse_rows(ea, idx) - rmse_rows(eb, idx) for idx in boot_indices(len(ea), n_boot)])
    lo, hi = interval(boots)
    verdict = "better" if d > threshold and lo > 0 else "worse" if d < -threshold and hi < 0 else "no difference"
    return {"d_rmse": d, "ci95": [lo, hi], "threshold_m": threshold, "verdict_for_b": verdict}


def tree_table(pair_csvs: list[Path]) -> pd.DataFrame:
    """Pair predictions of evaluate-drone -> one row per tree: field height, fused height and the branches, each the
    mean over the tree's pairs (as aggregate_tree_predictions)."""
    pairs = pd.concat([pd.read_csv(p) for p in pair_csvs], ignore_index=True)
    agg = {"height_m": "first", "height_pred_m": "mean", "tree_id": "size"}
    for c in ("h_stereo", "h_app", "alpha"):
        if c in pairs.columns:
            agg[c] = "mean"
    plot_col = "plot_id" if "plot_id" in pairs.columns else "site"
    agg[plot_col] = "first"
    t = pairs.groupby("tree_id").agg(agg).rename(columns={"tree_id": "n_pairs", plot_col: "plot_id"}).reset_index()
    return t


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--eval", nargs="+", required=True, help="evaluate-drone output folders")
    ap.add_argument("--prep", nargs="*", default=[], help="prepare_mission.py folders (labels_detail.csv: CHM heights)")
    ap.add_argument("--baseline-index", default=None, help="index.csv of the training data: the constant baseline")
    ap.add_argument("--primary-eval", nargs="*", default=[], help="evaluate-drone folders of the frozen ring_median result (Rv)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: choose a new folder (nothing is overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    csvs = [Path(e) / f"{a.split}_pair_predictions.csv" for e in a.eval]
    t = tree_table([c for c in csvs if c.exists()])
    y = t.height_m.to_numpy(float)
    rep = {"split": a.split, "evals": a.eval, "n_trees": int(len(t)), "n_plots": int(t["plot_id"].nunique()),
           "R0_t2_fused": metrics(t.height_pred_m, y) | {"ci95_trees": bootstrap_trees(t.height_pred_m, y),
                                                         "rmse_ci95_plots": bootstrap_plots(t.height_pred_m, y, t["plot_id"])}}
    if "h_app" in t.columns:
        rep["t2_appearance_branch"] = metrics(t.h_app, y)
        rep["t2_stereo_branch"] = metrics(t.h_stereo, y) if "h_stereo" in t.columns else None
        rep["alpha_mean"] = float(t.alpha.mean()) if "alpha" in t.columns else None
        rep["R1_fused_vs_appearance"] = paired_decision(t.h_app, t.height_pred_m, y)
    if a.primary_eval:
        prim = tree_table([c for c in (Path(e) / f"{a.split}_pair_predictions.csv" for e in a.primary_eval) if c.exists()])
        both = t.merge(prim[["tree_id", "height_pred_m"]], on="tree_id", suffixes=("", "_primary"))
        rep["Rv_variant_vs_primary"] = paired_decision(both.height_pred_m_primary, both.height_pred_m, both.height_m) | {
            "n_trees": int(len(both)), "primary": metrics(both.height_pred_m_primary, both.height_m)}
    if a.baseline_index:
        idx = pd.read_csv(a.baseline_index)
        const = float(idx.loc[idx.split == "train", "height_m"].mean())
        rep["constant_training_mean"] = {"value_m": const} | metrics(np.full(len(y), const), y)
    if a.prep:
        det = pd.concat([pd.read_csv(Path(p) / "labels_detail.csv") for p in a.prep], ignore_index=True)
        if "chm_max_m" in det.columns:
            chm = t.merge(det[["tree_id", "chm_max_m"]], on="tree_id", how="left")
            ok = chm.chm_max_m.notna()
            rep["ofo_chm_in_box"] = metrics(chm.chm_max_m[ok], chm.height_m[ok]) | {"n_without_chm": int((~ok).sum())}
            rep["t2_on_trees_with_chm"] = metrics(chm.height_pred_m[ok], chm.height_m[ok])
    per_plot = [{"plot_id": p} | metrics(g.height_pred_m, g.height_m) for p, g in t.groupby("plot_id")]
    rep["per_plot_t2"] = per_plot
    rep["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    rep["rule"] = "journal 451: R1 threshold 0.03 m, paired bootstrap of trees, 10 000 resamples, 95 % interval"
    t.to_csv(out / f"{a.split}_trees.csv", index=False)
    (out / f"{a.split}_report.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    (out / "run_meta.json").write_text(json.dumps({"tool": "scripts/ofo/compare.py", "argv": sys.argv[1:], "seed": SEED, "n_boot": N_BOOT,
                                                   "finished": rep["finished"]}, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in rep if k not in ("per_plot_t2", "evals")}, indent=1, default=float))


if __name__ == "__main__":
    main()
