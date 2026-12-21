"""Simple baselines on the FIVE-SITE test so the chapter-7 comparison table stands on one test set (audit critic 15.09, item
M6; journal 214).  Until now the constant and allometric baselines existed only on the old two-site 3 885 test
(docs/results_harv.md: allometry area -> h 3.12 BONA / 3.66 HARV, train mean 4.2), while the network rows are five-site numbers.

Baselines (all label-only, no imagery):
  const_train      - mean height of the train split (one number for every tree);
  const_site       - mean height of the train split of the tree's site;
  allometry_global - log h = a + b log(area), fitted on all train trees (crown area from the NEON Tree Crowns box, stored
                     in Instance.extra["area_m2"]); same protocol as treeheight.data.label_stats.allometry_baseline;
  allometry_site   - the same fitted per site.
Scored per instance (15 953 frame pairs, the convention of the network rows) and per tree (6 578 trees), with the metric
set of treeheight.training.metrics.regression_metrics (RMSE, MAE, bias, R2, within 1/2 m, delta_1.25, MSLE, nMAE).

    .venv/Scripts/python scripts/diagnostics/five_site_baselines.py --root data/neon_multi5_bl --out runs/baselines_multi5

Writes <out>/baselines.json, <out>/per_tree.csv, <out>/tree_meta.csv (cache of the .pt metadata) and prints the table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from ptmeta import read_meta  # noqa: E402
from treeheight.training.metrics import regression_metrics  # noqa: E402


def tree_meta(root: Path, out: Path) -> pd.DataFrame:
    cache = out / "tree_meta.csv"
    if cache.exists():
        return pd.read_csv(cache)
    ix = pd.read_csv(root / "index.csv")
    first = ix.sort_values("pair_rank").drop_duplicates("tree_id")   # one instance per tree
    rows = []
    for r in first.itertuples():
        m = read_meta(root / r.instance)
        rows.append({"tree_id": r.tree_id, "site": r.site, "split": r.split, "plot_id": r.plot_id, "height_m": r.height_m,
                     "area_m2": float((m.get("extra") or {}).get("area_m2", np.nan))})
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def fit_loglog(tr: pd.DataFrame) -> tuple[float, float]:
    x, y = np.log(tr.area_m2.to_numpy(float)), np.log(tr.height_m.to_numpy(float))
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/neon_multi5_bl")
    ap.add_argument("--out", default="runs/baselines_multi5")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    trees = tree_meta(root, out)
    trees = trees[trees.area_m2 > 0]
    tr, te = trees[trees.split == "train"], trees[trees.split == "test"].copy()
    ix = pd.read_csv(root / "index.csv")
    te_inst = ix[ix.split == "test"][["instance", "tree_id"]]
    # predictions per tree
    te["const_train"] = tr.height_m.mean()
    site_mean = tr.groupby("site").height_m.mean()
    te["const_site"] = te.site.map(site_mean)
    a_g, b_g = fit_loglog(tr)
    te["allometry_global"] = np.exp(a_g + b_g * np.log(te.area_m2))
    coef = {"global": {"a": a_g, "b": b_g, "n_train": int(len(tr))}}
    te["allometry_site"] = np.nan
    for s, g in tr.groupby("site"):
        a_s, b_s = fit_loglog(g)
        coef[s] = {"a": a_s, "b": b_s, "n_train": int(len(g))}
        m = te.site == s
        te.loc[m, "allometry_site"] = np.exp(a_s + b_s * np.log(te.loc[m, "area_m2"]))
    methods = ["const_train", "const_site", "allometry_global", "allometry_site"]
    res = {"root": str(root), "n_trees_train": int(len(tr)), "n_trees_test": int(len(te)), "train_mean_m": float(tr.height_m.mean()),
           "site_train_mean_m": {k: float(v) for k, v in site_mean.items()}, "coefficients": coef, "per_tree": {}, "per_instance": {},
           "per_site_per_tree": {}}
    inst = te_inst.merge(te[["tree_id", "height_m"] + methods], on="tree_id", how="inner")
    lines = ["| метод | на дерево (n) RMSE / MAE / смещ. / R² / < 2 м / δ1.25 | на инстанс (n) RMSE / MAE / смещ. |", "|:--|:--|:--|"]
    for m in methods:
        mt = regression_metrics(te[m].to_numpy(float), te.height_m.to_numpy(float))
        mi = regression_metrics(inst[m].to_numpy(float), inst.height_m.to_numpy(float))
        res["per_tree"][m] = mt; res["per_instance"][m] = mi
        res["per_site_per_tree"][m] = {s: regression_metrics(g[m].to_numpy(float), g.height_m.to_numpy(float))["rmse"] for s, g in te.groupby("site")}
        w2 = mt.get("within_2m", float("nan")); d = mt.get("delta_125", float("nan"))
        lines.append(f"| {m} | ({len(te)}) {mt['rmse']:.3f} / {mt['mae']:.3f} / {mt['bias']:+.2f} / {mt.get('r2', float('nan')):.3f} / {100 * w2:.0f} % / {100 * d:.0f} % "
                     f"| ({len(inst)}) {mi['rmse']:.3f} / {mi['mae']:.3f} / {mi['bias']:+.2f} |")
    print("\n".join(lines))
    print("per site (per tree RMSE):", json.dumps(res["per_site_per_tree"], indent=0)[:600])
    print("coefficients:", json.dumps(coef, indent=0))
    te.to_csv(out / "per_tree.csv", index=False)
    with open(out / "baselines.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
