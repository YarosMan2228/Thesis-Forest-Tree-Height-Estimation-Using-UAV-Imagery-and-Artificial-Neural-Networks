"""The results of the thesis against two forestry norms for tree height (journal 696, descriptive, no model is run).

    T (tree):   share of trees with |estimate - reference| <= 10 % of the reference height.
                Norm: FIA National Core Field Guide v9.5, Appendix 7, TOTAL LENGTH: +/- 10 % of true length, at least
                90 % of the time.
    S (stand):  |mean estimate - mean reference| / mean reference of a unit (test tile, site, plot).
                Norm: Latvian Cabinet Regulation No. 384 (21.06.2016), Annex 4, Table 1, row 3.2.2: mean height +/- 10 %.

Only stored predictions are read:
    runs/hybrid_multi5_final_s{0,1,2}/eval/test_predictions.csv     NEON five-site test, final model
    runs/odm_690/{uzvaras,lgia}/trees.csv                           own flights: FT / FT4, K2, photogrammetry (ODM)
    runs/ofo_ft_cv_669/test_trees.csv                               OFO plots: T2-R, fine-tuned by groups, OFO photogrammetry

    .venv/Scripts/python scripts/diagnostics/accuracy_norms_696.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/accuracy_norms_696"
TOL = 0.10
CLASSES = [(3, 10), (10, 15), (15, 20), (20, 99)]       # as lgia_drone_test.CLASSES
MIN_TREES = 12                                          # 4 measuring points x 3 trees, Regulation No. 384, Annex 5


def tree_level(h, e):
    h, e = np.asarray(h, float), np.asarray(e, float)
    err = e - h
    out = dict(n=int(len(h)), mean_h=float(h.mean()), rmse=float(np.sqrt((err ** 2).mean())),
               rel_rmse=float(np.sqrt((err ** 2).mean()) / h.mean()), within_10pct=float((np.abs(err) <= TOL * h).mean()),
               within_20pct=float((np.abs(err) <= 0.2 * h).mean()), classes={})
    for lo, hi in CLASSES:
        m = (h >= lo) & (h < hi)
        if m.any():
            out["classes"][f"{lo}-{hi}"] = dict(n=int(m.sum()), within_10pct=float((np.abs(err[m]) <= TOL * h[m]).mean()))
    return out


def stand_level(df, unit, h, e, min_trees=1):
    rows = []
    for u, g in df.groupby(unit):
        if len(g) < min_trees:
            continue
        mh, me = float(g[h].mean()), float(g[e].mean())
        rows.append(dict(unit=str(u), n=int(len(g)), mean_ref=mh, mean_est=me, rel_dev=(me - mh) / mh))
    dev = np.array([abs(r["rel_dev"]) for r in rows])
    return dict(units=len(rows), within_10pct=int((dev <= TOL).sum()), median_abs_rel_dev=float(np.median(dev)),
                max_abs_rel_dev=float(dev.max()), rows=rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}

    # NEON five-site test, final model, three seeds
    neon = {}
    for s in (0, 1, 2):
        d = pd.read_csv(ROOT / f"runs/hybrid_multi5_final_s{s}/eval/test_predictions.csv")
        neon[f"seed{s}"] = dict(tree=tree_level(d.height_m, d.height_pred_m),
                                stand=stand_level(d, "plot_id", "height_m", "height_pred_m"))
    res["neon_test"] = neon

    # own flights
    for name, net, units in (("uzvaras", "FT_s0", None), ("lgia", "FT4_s0", "site")):
        d = pd.read_csv(ROOT / f"runs/odm_690/{name}/trees.csv")
        if units is None:
            d["unit"] = name
            units = "unit"
        res[name] = {lab: dict(tree=tree_level(d.h, d[col]), stand=stand_level(d, units, "h", col))
                     for lab, col in (("net", net), ("K2", "K2"), ("ODM", "P1_r2"))}
        res[name]["net_name"] = net

    # Open Forest Observatory plots, field heights as reference
    d = pd.read_csv(ROOT / "runs/ofo_ft_cv_669/test_trees.csv")
    ofo = {lab: dict(tree=tree_level(d.height_m, d[col]), stand=stand_level(d, "plot_id", "height_m", col, MIN_TREES))
           for lab, col in (("T2R", "T2R"), ("FT_cv", "FT"))}
    c = d[d.chm_max_m.notna()]
    ofo["OFO_photogrammetry"] = dict(tree=tree_level(c.height_m, c.chm_max_m),
                                     stand=stand_level(c, "plot_id", "height_m", "chm_max_m", MIN_TREES))
    res["ofo"] = ofo

    (OUT / "accuracy_norms.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    def line(label, r):
        t, s = r["tree"], r["stand"]
        cl = "  ".join(f"{k}: {v['within_10pct']:.0%} (n={v['n']})" for k, v in t["classes"].items())
        print(f"{label:34s} n={t['n']:6d} mean h {t['mean_h']:5.1f}  RMSE {t['rmse']:5.2f} ({t['rel_rmse']:.0%})  "
              f"within 10 %: {t['within_10pct']:.1%}  within 20 %: {t['within_20pct']:.1%} | units within 10 %: "
              f"{s['within_10pct']}/{s['units']} (median {s['median_abs_rel_dev']:.1%}, max {s['max_abs_rel_dev']:.1%})")
        print(f"{'':34s} {cl}")

    for s in neon:
        line(f"NEON test, final model, {s}", neon[s])
    for name in ("uzvaras", "lgia"):
        for lab in ("net", "K2", "ODM"):
            line(f"{name}: {res[name]['net_name'] if lab == 'net' else lab}", res[name][lab])
        for lab in ("net", "ODM"):
            for r in res[name][lab]["stand"]["rows"]:
                print(f"{'':10s}{lab:4s} {r['unit']:8s} n={r['n']:4d} ref {r['mean_ref']:5.2f} est {r['mean_est']:5.2f} dev {r['rel_dev']:+.1%}")
    for lab in ofo:
        line(f"OFO: {lab}", ofo[lab])
    print("wrote", OUT / "accuracy_norms.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
