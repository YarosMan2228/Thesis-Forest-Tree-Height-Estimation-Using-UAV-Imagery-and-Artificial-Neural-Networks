"""Numbers added in thesis v15 (journal 677): MAE next to RMSE and bias in the result tables (committee remark "use MAE and
mean"), computed from the per-tree tables and metric files that produced the RMSE values of v14.  No model is run.

    .venv/Scripts/python scripts/thesis_edits/numbers_v15.py        -> runs/thesis_v15/numbers_v15.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/thesis_v15"
CLASSES = [(3, 10), (10, 15), (15, 20), (20, 99)]


def m(t: pd.DataFrame, c: str) -> dict:
    e = t[c] - t.h
    return {"n": int(len(t)), "rmse": round(float(np.sqrt((e ** 2).mean())), 2), "mae": round(float(e.abs().mean()), 2),
            "bias": round(float(e.mean()), 2)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    # ---- Table 7.2: NEON five-site test, per instance
    b = json.load(open(ROOT / "runs/baselines_multi5/baselines.json"))
    key = "per_instance" if "per_instance" in b else [k for k in b if "inst" in k][0]
    res["neon_baselines_" + key] = {k: {q: round(v[q], 3) for q in ("n", "rmse", "mae", "bias", "within_2m")} for k, v in b[key].items()}
    nets = {"stereo_alone": "multi5_baseline_v1", "appearance_alone": "single_image_multi5"}
    nets.update({f"final_s{s}": f"hybrid_multi5_final_s{s}" for s in (0, 1, 2)})
    res["neon_networks"] = {}
    for k, r in nets.items():
        d = json.load(open(ROOT / f"runs/{r}/eval/test_metrics.json"))["overall"]
        res["neon_networks"][k] = {q: round(d[q], 3) for q in ("n", "rmse", "mae", "bias", "within_2m")}
    f = [res["neon_networks"][f"final_s{s}"] for s in (0, 1, 2)]
    res["neon_networks"]["final_mean"] = {q: round(float(np.mean([x[q] for x in f])), 3) for q in ("rmse", "mae", "bias", "within_2m")}
    res["neon_networks"]["final_sd"] = {q: round(float(np.std([x[q] for x in f], ddof=1)), 3) for q in ("rmse", "mae", "bias")}
    # ---- Table 7.4: Uzvaras park
    U = pd.read_csv(ROOT / "runs/relabel_643/uzvaras_trees_new.csv")
    res["uzvaras"] = {c: {"all": m(U, c), **{f"{lo}-{hi}": m(U[(U.h > lo) & (U.h <= hi)], c) for lo, hi in CLASSES}}
                      for c in ("FT", "FT_S", "K2", "T2R")}
    res["uzvaras"]["constant"] = {"rmse": round(float(np.sqrt(((U.h - U.h.mean()) ** 2).mean())), 2),
                                  "mae": round(float((U.h - U.h.mean()).abs().mean()), 2)}
    # ---- Table 7.5: LGIA forest sites
    L = pd.read_csv(ROOT / "runs/relabel_643/lgia_trees_new.csv")
    res["lgia"] = {c: {"all": m(L, c), **{s: m(g, c) for s, g in L.groupby("site")}} for c in ("K2", "FT", "FT4", "FT4_S")}
    res["lgia"]["constant"] = {"rmse": round(float(np.sqrt(((L.h - L.h.mean()) ** 2).mean())), 2),
                               "mae": round(float((L.h - L.h.mean()).abs().mean()), 2)}
    # ---- Table 7.6: all own sites
    D = pd.read_csv(ROOT / "runs/ft_yaw_644/dev_trees.csv")
    rows = {}
    for fold, name in (("F2_test_Kronvalda", "Kronvalda"), ("F1_test_Kipsala", "Kipsala"), ("F3_test_Mezaparks", "Mezaparks")):
        t = D[D.fold == fold]
        rows[name] = {"K2": m(t, "K2"), "FT": m(t, "FT"), "FT_S": m(t, "FT_S")}
    rows["Riga3"] = {"K2": m(D, "K2"), "FT": m(D, "FT"), "FT_S": m(D, "FT_S")}
    rows["Uzvaras"] = {"K2": m(U, "K2"), "FT": m(U, "FT"), "FT_S": m(U, "FT_S")}
    for s, g in L.groupby("site"):
        rows[s] = {"K2": m(g, "K2"), "FT": m(g, "FT4"), "FT_S": m(g, "FT4_S")}
    rows["LGIA"] = {"K2": m(L, "K2"), "FT": m(L, "FT4"), "FT_S": m(L, "FT4_S")}
    res["sites"] = rows
    # ---- error of the site MEAN height (stand level) against the per-tree error, fine-tuned model
    res["stand_level"] = {k: {"per_tree_rmse": v["FT"]["rmse"], "per_tree_mae": v["FT"]["mae"], "error_of_site_mean": v["FT"]["bias"]}
                          for k, v in rows.items()}
    json.dump(res, open(OUT / "numbers_v15.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
