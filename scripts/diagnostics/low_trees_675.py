"""Journal 675 (descriptive, no training): why the fine-tuned models overestimate the 3-10 m trees of the own flights.

For every test tree of Uzvaras park (306) and the LGIA forest sites (352) the tallest OTHER lidar tree top inside the
patch footprint (radius 12.8 m = half of the 256 px patch at 0.10 m) is taken from tree_tops.csv of the series, and the
error of the existing predictions (frozen T2-R, control FT-Y / FT4-Y, their stereo branch, the model with OFO of
journal 673) is split by how much that neighbour is taller than the tree itself.

    .venv/Scripts/python scripts/diagnostics/low_trees_675.py            -> runs/low_trees_675/low_trees_675.json, *_trees.csv
    .venv/Scripts/python scripts/diagnostics/low_trees_675.py --main     -> the same for the main models FT / FT4 (thesis v15, Table A5.5)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "drone"))
import final_drone_test as fd  # noqa: E402
import lgia_drone_test as lg  # noqa: E402
import retrain_yaw_644 as ry  # noqa: E402
import riga_ofo_672 as ro  # noqa: E402

ROOT = lg.ROOT
OUT = ROOT / "runs/low_trees_675"
RADIUS_M = 12.8
GROUPS = [(-99, 2, "no taller neighbour (< 2 m)"), (2, 10, "neighbour taller by 2-10 m"), (10, 99, "neighbour taller by > 10 m")]
MODELS = ["T2R", "CTRL", "CTRL_S", "NEW"]


def neighbour_max(tops: pd.DataFrame) -> pd.Series:
    """Tallest other tree top within RADIUS_M of every tree top (NaN when there is none)."""
    xy, h = tops[["x", "y"]].to_numpy(), tops.h_ref.to_numpy()
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    near = (d <= RADIUS_M) & (d > 0)
    return pd.Series([h[m].max() if m.any() else np.nan for m in near], index=tops.tree_id)


def table(name: str, series: list[str], ctrl: str, main: bool = False) -> pd.DataFrame:
    rd = lambda p: pd.read_csv(Path(p) / "test_pair_predictions.csv")  # noqa: E731
    sites = pd.read_csv(lg.SITES)[["id", "x", "y"]]
    parts = []
    for s in series:
        d = ROOT / ry.RL / name / s
        p = rd(d / "eval_t2r")[["instance", "tree_id", "height_m", "height_pred_m"]].rename(columns={"height_pred_m": "T2R"})
        # main=True: the main models of the thesis (FT in the park, FT4 in the forest, fine-tuned on the earlier labels)
        ctrl_dir = d / ("eval_ft" if name == "uzvaras" else "eval_ft4") if main else ro.Y / name / s / f"eval_{ctrl}"
        for path, c in ((ctrl_dir, "CTRL"), (ROOT / "runs/riga_ofo_672" / name / s / "eval_new", "NEW")):
            e = rd(path).rename(columns={"height_pred_m": c, "h_stereo": c + "_S", "h_app": c + "_A"})
            p = p.merge(e[["instance", c, c + "_S", c + "_A"]], on="instance")
        tops = pd.read_csv(d / "tree_tops.csv")
        p = p.merge(tops[["tree_id", "x", "y"]], on="tree_id", how="left")
        p["nb_max"] = p.tree_id.map(neighbour_max(tops))
        p["site"] = lg.nearest_site(p.x.mean(), p.y.mean(), sites) if name == "lgia" else s
        p["series"] = s
        p["tree_id"] = s + ":" + p.tree_id.astype(str)
        parts.append(p)
    P = pd.concat(parts, ignore_index=True)
    P["phys"] = fd.physical_ids(P)
    cols = ["T2R", "CTRL", "CTRL_S", "CTRL_A", "NEW", "NEW_S", "NEW_A", "nb_max"]
    T = P.groupby("phys").agg(h=("height_m", "mean"), site=("site", "first"), **{c: (c, "mean") for c in cols}).reset_index()
    T["dn"] = T.nb_max.fillna(0) - T.h
    return T


def stats(g: pd.DataFrame) -> dict:
    out = {"n": int(len(g)), "mean_h": round(float(g.h.mean()), 2), "mean_nb_max": round(float(g.nb_max.mean()), 2)}
    for c in MODELS:
        e = g[c] - g.h
        out[c] = {"rmse": round(float(np.sqrt((e ** 2).mean())), 2), "mae": round(float(e.abs().mean()), 2), "bias": round(float(e.mean()), 2)}
    return out


def main(main_models: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"radius_m": RADIUS_M, "control": "FT / FT4 (main models)" if main_models else "FT-Y / FT4-Y"}
    tag = "_main" if main_models else ""
    for name, (_, tname, series, _, ctrl) in (("A", ro.VAR["A"]), ("B", ro.VAR["B"])):
        T = table(tname, series, ctrl, main_models)
        T.to_csv(OUT / f"{tname}_trees{tag}.csv", index=False)
        low = T[(T.h > 3) & (T.h <= 10)]
        r = {"n_all": int(len(T)), "all": stats(T), "low_3_10": stats(low),
             "low_by_neighbour": {lab: stats(g) for lo, hi, lab in GROUPS if len(g := low[(low.dn > lo) & (low.dn <= hi)]) > 2}}
        v = low.dropna(subset=["nb_max"])
        r["low_corr"] = {c: {"with_own_height": round(float(np.corrcoef(v[c], v.h)[0, 1]), 2),
                             "with_tallest_neighbour": round(float(np.corrcoef(v[c], v.nb_max)[0, 1]), 2)} for c in MODELS}
        # the same error measured against the tallest tree of the patch instead of the labelled tree
        tall = np.maximum(low.h, low.nb_max.fillna(0))
        r["low_rmse_vs_tallest_in_patch"] = {c: round(float(np.sqrt(((low[c] - tall) ** 2).mean())), 2) for c in MODELS}
        r["low_bias_vs_tallest_in_patch"] = {c: round(float((low[c] - tall).mean()), 2) for c in MODELS}
        r["low_alpha_note"] = "CTRL_S = stereo branch, CTRL_A = appearance branch of the control"
        r["low_branch_bias"] = {c: round(float((low[c] - low.h).mean()), 2) for c in ("CTRL_S", "CTRL_A", "NEW_S", "NEW_A")}
        r["low_mean_estimate"] = {c: round(float(low[c].mean()), 2) for c in ("T2R", "CTRL", "CTRL_S", "CTRL_A")}
        res[tname] = r
    json.dump(res, open(OUT / f"low_trees_675{tag}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main("--main" in sys.argv)
