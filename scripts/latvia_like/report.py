"""Tree-level report of a check on trees close to Latvian ones (journals 479-481): every model's RMSE, bias, slope and share
within 2 m with 95 % bootstrap intervals over trees (the prediction of a tree is the mean over its pairs), the paired
decisions of the rule recorded in advance (threshold 0.03 m, paired bootstrap over trees, 10 000 draws) against the
primary model, and descriptive rows: a constant equal to the mean training label and, if given, a lidar reference.

    .venv/Scripts/python scripts/latvia_like/report.py --index data/latvia_like/krk_render/index.csv \
        --pred T2=runs/krk_eval/render_hybrid_s0/test_predictions.csv --pred app=runs/krk_eval/single_image_multi5/test_predictions.csv \
        --primary T2 --compare app --constant 12.90 --out runs/krk_report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ofo"))
from compare import bootstrap_trees, metrics, paired_decision  # noqa: E402


def tree_table(index: pd.DataFrame, preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per tree: reference height and the mean prediction of every model over the tree's pairs."""
    out = None
    for name, p in preds.items():
        m = p[["instance", "height_pred_m"]].merge(index[["instance", "tree_id", "height_m", "plot_id"]], on="instance")
        g = m.groupby("tree_id").agg(height_m=("height_m", "first"), plot_id=("plot_id", "first"), **{name: ("height_pred_m", "mean")})
        out = g if out is None else out.join(g[[name]], how="inner")
    return out.reset_index()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--pred", action="append", required=True, help="label=predictions csv (repeatable)")
    ap.add_argument("--primary", required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="labels decided against the primary (rule recorded in advance)")
    ap.add_argument("--constant", type=float, default=None, help="mean training label (descriptive)")
    ap.add_argument("--reference-col", default=None, help="extra per-tree reference csv: tree_id,<name> (descriptive)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: choose a new folder (nothing is overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(a.index)
    preds = {}
    for spec in a.pred:
        name, path = spec.split("=", 1)
        preds[name] = pd.read_csv(path)
    t = tree_table(index, preds)
    y = t.height_m.to_numpy(float)
    rep = {"n_trees": int(len(t)), "n_plots": int(t.plot_id.nunique()), "models": {}, "decisions": {},
           "rule": "journal 479: threshold 0.03 m, paired bootstrap over trees, 10 000 draws, 95 % interval"}
    for name in preds:
        rep["models"][name] = metrics(t[name].to_numpy(float), y) | {"ci95_trees": bootstrap_trees(t[name], y)}
    for name in a.compare:
        rep["decisions"][f"{a.primary}_vs_{name}"] = paired_decision(t[name], t[a.primary], y)
    if a.constant is not None:
        rep["constant"] = {"value_m": a.constant} | metrics(np.full(len(y), a.constant), y)
    if a.reference_col:
        r = pd.read_csv(a.reference_col)
        col = [c for c in r.columns if c != "tree_id"][0]
        m = t.merge(r, on="tree_id", how="left")
        ok = m[col].notna()
        rep["reference_" + col] = metrics(m.loc[ok, col].to_numpy(float), m.loc[ok, "height_m"].to_numpy(float))
    rep["per_plot_primary"] = [{"plot_id": p} | metrics(g[a.primary].to_numpy(float), g.height_m.to_numpy(float)) for p, g in t.groupby("plot_id")]
    t.to_csv(out / "trees.csv", index=False)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    (out / "run_meta.json").write_text(json.dumps({"tool": "scripts/latvia_like/report.py", "argv": sys.argv[1:]}, indent=1), encoding="utf-8")
    fmt = lambda m: f"RMSE {m['rmse']:.2f} m, bias {m['bias']:+.2f} m, slope {m['slope']:.2f}, within 2 m {m['within_2m']:.0%}"
    print(f"trees {len(t)}, plots {t.plot_id.nunique()}")
    for name, m in rep["models"].items():
        print(f"  {name}: {fmt(m)}; RMSE CI {m['ci95_trees']['rmse'][0]:.2f}-{m['ci95_trees']['rmse'][1]:.2f}")
    for k, d in rep["decisions"].items():
        print(f"  {k}: dRMSE {d['d_rmse']:+.3f} m, CI {d['ci95'][0]:+.3f}..{d['ci95'][1]:+.3f}, {d['verdict_for_b']}")
    if "constant" in rep:
        print(f"  constant {a.constant}: {fmt(rep['constant'])}")
    for k in rep:
        if k.startswith("reference_"):
            print(f"  {k}: {fmt(rep[k])}")


if __name__ == "__main__":
    main()
