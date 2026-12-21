"""Paired comparison of two prediction sets on the same trees (brief 25.09: decision rules of journals 384, 386, 388).

Each side is an evaluation ``<split>_predictions.csv`` plus the ``index.csv`` of its dataset; instances are matched
across builds by (tree_id, pair_rank), the tree is the unit (mean prediction over the tree's matched pairs), and the RMSE
difference (B - A) gets a paired bootstrap over trees.  Default: 10 000 draws, seed 20260925, 95 % percentile interval,
threshold 0.03 m - the numbers recorded before the runs.  Output goes to a NEW folder (json + md); nothing is overwritten.

    .venv/Scripts/python scripts/diagnostics/paired_tree_compare.py \\
        --a runs/hybrid_multi5_final_s0/eval_niwo_b1_hframe/val_predictions.csv --a-index data/neon_niwo_hframe/index.csv \\
        --b runs/hybrid_multi5_rot_s0/eval_niwo_b1_hframe/val_predictions.csv --b-index data/neon_niwo_rot_hframe/index.csv \\
        --label-a "final_s0 aligned" --label-b "rot_s0 rotated" --out runs/b1_compare/c16_s0_val
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLD_M = 0.03


def load_side(pred_csv: str | Path, index_csv: str | Path) -> pd.DataFrame:
    """Predictions joined with their dataset index -> instance, tree_id, pair_rank, site, height_m, height_pred_m."""
    p = pd.read_csv(pred_csv)
    idx = pd.read_csv(index_csv, usecols=["instance", "tree_id", "pair_rank"])
    m = p.merge(idx, on="instance", how="left", validate="one_to_one", suffixes=("_pred", ""))
    if m["tree_id"].isna().any():
        raise ValueError(f"{int(m['tree_id'].isna().sum())} predictions of {pred_csv} are not in {index_csv}")
    for key in ("tree_id", "pair_rank"):  # newer evaluation CSVs carry the tree identity themselves: it must agree
        if f"{key}_pred" in m.columns:
            if not m[f"{key}_pred"].astype(str).equals(m[key].astype(str)):
                raise ValueError(f"{key} in {pred_csv} differs from {index_csv}")
            m = m.drop(columns=f"{key}_pred")
    return m[["instance", "tree_id", "pair_rank", "site", "height_m", "height_pred_m"]]


def per_tree(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Intersection on (tree_id, pair_rank); one row per tree with both mean predictions and the label."""
    key = ["tree_id", "pair_rank"]
    j = a.merge(b, on=key, suffixes=("_a", "_b"), how="inner")
    lab = (j["height_m_a"] - j["height_m_b"]).abs().max() if len(j) else 0.0
    if lab > 1e-3:
        raise ValueError(f"labels differ between the two sides by up to {lab:.4f} m: not the same trees")
    t = j.groupby("tree_id").agg(site=("site_a", "first"), height_m=("height_m_a", "first"),
                                 pred_a=("height_pred_m_a", "mean"), pred_b=("height_pred_m_b", "mean"),
                                 n_pairs=("pair_rank", "size")).reset_index()
    info = {"instances_a": int(len(a)), "instances_b": int(len(b)), "matched_instances": int(len(j)),
            "trees": int(len(t)), "only_a": int(len(a) - len(j)), "only_b": int(len(b) - len(j))}
    return t, info


def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(e))))


def paired_bootstrap(ea: np.ndarray, eb: np.ndarray, n: int = 10_000, seed: int = 20260925) -> tuple[float, float, float]:
    """RMSE(B) - RMSE(A) and its 95 % percentile interval from resampling trees."""
    rng = np.random.default_rng(seed)
    k = len(ea)
    idx = rng.integers(0, k, size=(n, k))
    d = np.sqrt(np.mean(eb[idx] ** 2, axis=1)) - np.sqrt(np.mean(ea[idx] ** 2, axis=1))
    return rmse(eb) - rmse(ea), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _group(g: pd.DataFrame, n: int, seed: int) -> dict:
    ga, gb = (g.pred_a - g.height_m).to_numpy(), (g.pred_b - g.height_m).to_numpy()
    d, lo, hi = paired_bootstrap(ga, gb, n, seed)
    return {"n_trees": int(len(g)), "rmse_a": rmse(ga), "rmse_b": rmse(gb), "bias_a": float(ga.mean()), "bias_b": float(gb.mean()),
            "diff_b_minus_a": d, "ci95": [lo, hi],
            "b_better_by_threshold": bool(d < -THRESHOLD_M and hi < 0), "b_worse_by_threshold": bool(d > THRESHOLD_M and lo > 0)}


def class_label(lo: float, hi: float) -> str:
    """Name of the height class [lo, hi) in metres: '<10', '10-20', '>=20'."""
    if lo == -np.inf:
        return f"<{hi:g}"
    return f">={lo:g}" if hi == np.inf else f"{lo:g}-{hi:g}"


def summarize(t: pd.DataFrame, n: int = 10_000, seed: int = 20260925, height_classes: tuple[float, ...] = ()) -> dict:
    """Whole set, per site and (if ``height_classes`` edges are given) per class of the reference height [lo, hi)."""
    out = _group(t, n, seed)
    out["by_site"] = {str(s): _group(g, n, seed) for s, g in t.groupby("site")}
    if height_classes:
        edges = [-np.inf, *sorted(height_classes), np.inf]
        out["by_height_class"] = {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            g = t[(t.height_m >= lo) & (t.height_m < hi)]
            if len(g):
                out["by_height_class"][class_label(lo, hi)] = _group(g, n, seed)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--a-index", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--b-index", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20260925)
    ap.add_argument("--height-classes", type=float, nargs="*", default=[],
                    help="edges in metres of the reference-height classes also reported, e.g. 10 20 -> <10, 10-20, >=20 (journal 503)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: choose a new folder (nothing is overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    t, info = per_tree(load_side(a.a, a.a_index), load_side(a.b, a.b_index))
    res = {"a": {"label": a.label_a, "pred": a.a, "index": a.a_index}, "b": {"label": a.label_b, "pred": a.b, "index": a.b_index},
           "match": info, "boot": a.boot, "seed": a.seed, "threshold_m": THRESHOLD_M,
           **summarize(t, a.boot, a.seed, tuple(a.height_classes))}
    (out / "compare.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    t.to_csv(out / "trees.csv", index=False)
    lines = [f"| | trees | RMSE {a.label_a} | RMSE {a.label_b} | B − A, m | 95 % CI | bias A / B |", "|---|---|---|---|---|---|---|"]
    rows = [("all", res)] + list(res["by_site"].items()) + [(f"h {k} m", v) for k, v in res.get("by_height_class", {}).items()]
    for name, r in rows:
        lines.append(f"| {name} | {r['n_trees']} | {r['rmse_a']:.3f} | {r['rmse_b']:.3f} | {r['diff_b_minus_a']:+.3f} | "
                     f"[{r['ci95'][0]:+.3f}; {r['ci95'][1]:+.3f}] | {r['bias_a']:+.2f} / {r['bias_b']:+.2f} |")
    (out / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
