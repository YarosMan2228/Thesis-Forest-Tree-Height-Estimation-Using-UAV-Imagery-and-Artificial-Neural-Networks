"""Journal 644: the FT / FT4 recipe (journals 595 / 616) re-run on the labels re-projected with the flight yaw (journal 643).

    build    : ds_gsd010 of the 17.10 series with the new labels (same recipe); fold and final dataset roots
    dev      : LOSO folds of Riga (Kipsala / Kronvalda / Mezaparks): FT-Y per fold; FT-Y, old fold FT, T2-R, mix on the
               new test labels of the held-out site
    final    : FT-Y (3 Riga sites) and FT4-Y (Riga + Uzvaras) on all their labels
    test     : FT-Y vs FT on Uzvaras (new labels), FT4-Y vs FT4 on LGIA (new labels)
    decide   : rules R-Y2a (dev), R-Y2 (Uzvaras), R-Y3 (LGIA)

No visual check exists for the new labels, so no label is dropped as 'empty' (the old recipe dropped them).

    .venv/Scripts/python scripts/drone/retrain_yaw_644.py build --out runs/ft_yaw_644
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_drone_test as fd  # noqa: E402
import lgia_drone_test as lg  # noqa: E402
import own_flight_finetune as ff  # noqa: E402

ROOT = lg.ROOT
RL = "runs/relabel_643"
NOVIS = f"{RL}/novis.csv"
S17 = {"A_35m": "park_35", "B_40m": "park_40", "C_50m": "park_50", "kipsala_50m": "kipsala_50"}
SERIES_Y = {
    "kipsala_50": ("Kipsala", f"{RL}/riga17/kipsala_50m", NOVIS),
    "park_35": ("Kronvalda", f"{RL}/riga17/A_35m", NOVIS),
    "park_40": ("Kronvalda", f"{RL}/riga17/B_40m", NOVIS),
    "park_50": ("Kronvalda", f"{RL}/riga17/C_50m", NOVIS),
    "mez_s47": ("Mezaparks", f"{RL}/mezaparks/s47_50m", NOVIS),
    "mez_s57": ("Mezaparks", f"{RL}/mezaparks/s57_50m", NOVIS),
}
SERIES_UZV_Y = {f"uzv_{s}": ("Uzvaras", f"{RL}/uzvaras/{s}_50m", NOVIS) for s in ("s02", "s03", "s14", "s26", "s34")}
OLD_FT = {fold: f"runs/ft_own_riga_595/{fold}/model/best.pt" for fold in ff.FOLDS}
FT, FT4 = "runs/ft_own_riga_595/FINAL_all_sites/model/best.pt", "runs/ft_own_riga_616/FINAL4_all_sites/model/best.pt"


def build(out: Path):
    (ROOT / NOVIS).write_text("crop_idx,visual\n")
    for name in S17:
        od = ROOT / RL / "riga17" / name
        if not (od / "ds_gsd010" / "index.csv").exists():
            ff._run(["-m", "treeheight", "build-drone-dataset", "--frames", str(ROOT / "data/drone_lv/2026-10-17_series" / name),
                     "--labels", str(od / "labels.csv"), "--out", str(od / "ds_gsd010"), "--target-gsd", "0.10", "--align", "ground",
                     "--pair-steps", "1", "2", "--altitude-by-frame", str(od / "altitude_by_frame.csv"), "--allow-baro"], od / "build.log")
        print(name, len(pd.read_csv(od / "ds_gsd010" / "index.csv")), "instances", flush=True)
    for fold, site in ff.FOLDS.items():
        ff.build_fold(out / fold / "data", SERIES_Y, site)
    ff.build_fold(out / "FINAL_Y" / "data", SERIES_Y, None)
    ff.build_fold(out / "FINAL4_Y" / "data", {**SERIES_Y, **SERIES_UZV_Y}, None)


def train_one(data: Path, md: Path, log: Path):
    if (md / "best.pt").exists():
        return
    ff._run(["-m", "treeheight", "train", "--config", ff.CONFIG, "--set", f"data.root={data}", f"train.out_dir={md}"], log)
    print(md, "trained", flush=True)


def eval_one(ck: str, data: Path, od: Path):
    if (od / "test_pair_predictions.csv").exists():
        return
    od.parent.mkdir(parents=True, exist_ok=True)
    ff._run(["-m", "treeheight", "evaluate-drone", "--checkpoint", str(ck), "--data", str(data), "--split", "test", "--z0-mode", "zero",
             "--out", str(od)], od.parent / f"{od.name}.log")


def dev(out: Path):
    sha0 = {k: ff._sha(ROOT / v) for k, v in (("t2r", ff.T2R), ("ft", FT), ("ft4", FT4))}
    for fold in ff.FOLDS:
        train_one(out / fold / "data", out / fold / "model_Y", out / fold / "train_Y.log")
        for tag, ck in (("y", out / fold / "model_Y" / "best.pt"), ("ft", ROOT / OLD_FT[fold]), ("t2r", ROOT / ff.T2R), ("mix", ROOT / ff.MIX)):
            eval_one(ck, out / fold / "data", out / fold / f"eval_{tag}")
        print(fold, "dev done", flush=True)
    assert sha0 == {k: ff._sha(ROOT / v) for k, v in (("t2r", ff.T2R), ("ft", FT), ("ft4", FT4))}


def final(out: Path):
    train_one(out / "FINAL_Y" / "data", out / "FINAL_Y" / "model", out / "FINAL_Y" / "train.log")
    train_one(out / "FINAL4_Y" / "data", out / "FINAL4_Y" / "model", out / "FINAL4_Y" / "train.log")
    for s in ("s02", "s03", "s14", "s26", "s34"):
        eval_one(out / "FINAL_Y" / "model" / "best.pt", ROOT / RL / "uzvaras" / f"{s}_50m" / "ds_gsd010", out / "uzvaras" / f"{s}_50m" / "eval_fty")
    for s in ("s12_50m", "s22_51m", "s35_51m", "s52_48m"):
        eval_one(out / "FINAL4_Y" / "model" / "best.pt", ROOT / RL / "lgia" / s / "ds_gsd010", out / "lgia" / s / "eval_ft4y")
    print("FINAL_DONE", flush=True)


def fold_pairs(out: Path, fold: str) -> pd.DataFrame:
    rd = lambda t: pd.read_csv(out / fold / f"eval_{t}" / "test_pair_predictions.csv")  # noqa: E731
    p = rd("t2r")[["instance", "tree_id", "height_m", "height_pred_m", "h_stereo"]].rename(columns={"height_pred_m": "T2R", "h_stereo": "T2R_S"})
    for t, c in (("mix", "MIX"), ("ft", "FT"), ("y", "FTY")):
        e = rd(t).rename(columns={"height_pred_m": c, "h_stereo": c + "_S"})
        p = p.merge(e[["instance", c, c + "_S"]], on="instance")
    w = np.clip((p.T2R - 15) / 5, 0, 1)
    p["K2"] = (1 - w) * p.T2R + w * p.MIX
    p["fold"] = fold
    return p


def desc(t, cols):
    o = {"n": int(len(t)), "constant": round(lg.rm(t.h - t.h.mean()), 2)}
    for c in cols:
        e = t[c] - t.h
        o[c] = dict(rmse=round(lg.rm(e), 2), bias=round(float(e.mean()), 2), r=round(float(np.corrcoef(t[c], t.h)[0, 1]), 2),
                    slope=round(float(np.polyfit(t.h, t[c], 1)[0]), 2))
    return o


def rule(t, a, b, by=None, thr=-0.03, fold_tol=None):
    r = lg.paired(t, a, b)
    ok = r["diff"] < thr and r["ci"][1] < 0
    if by is not None:
        worst = max(lg.rm(g[a] - g.h) - lg.rm(g[b] - g.h) for _, g in t.groupby(by))
        r["worst_group_excess"] = round(float(worst), 3)
        ok = ok and worst <= fold_tol
    r["accepted"] = bool(ok)
    return r


def decide(out: Path):
    res = {}
    cols = ["K2", "T2R", "T2R_S", "FT", "FT_S", "FTY", "FTY_S"]
    if all((out / f / "eval_y" / "test_pair_predictions.csv").exists() for f in ff.FOLDS):
        P = pd.concat([fold_pairs(out, f) for f in ff.FOLDS], ignore_index=True)
        T = P.groupby("tree_id").agg(h=("height_m", "mean"), fold=("fold", "first"), **{c: (c, "mean") for c in cols}).reset_index()
        T.to_csv(out / "dev_trees.csv", index=False)
        res["R-Y2a_dev_FTY_vs_FT"] = rule(T, "FTY", "FT", by="fold", thr=-0.10, fold_tol=0.3)
        res["dev"] = {"all": desc(T, cols), "folds": {f: desc(g, cols) for f, g in T.groupby("fold")},
                      "FTY_S_vs_FT_S": lg.paired(T, "FTY_S", "FT_S")}
    sites = pd.read_csv(lg.SITES)[["id", "x", "y"]]
    for name, series, new, old, rid in (("uzvaras", ["s02_50m", "s03_50m", "s14_50m", "s26_50m", "s34_50m"], "fty", "FT", "R-Y2_uzvaras_FTY_vs_FT"),
                                        ("lgia", ["s12_50m", "s22_51m", "s35_51m", "s52_48m"], "ft4y", "FT4", "R-Y3_lgia_FT4Y_vs_FT4")):
        if not all((out / name / s / f"eval_{new}" / "test_pair_predictions.csv").exists() for s in series):
            continue
        parts = []
        for s in series:
            d = ROOT / RL / name / s
            rd = lambda p: pd.read_csv(p / "test_pair_predictions.csv")  # noqa: E731
            p = rd(d / "eval_t2r")[["instance", "tree_id", "height_m", "height_pred_m", "h_stereo"]].rename(columns={"height_pred_m": "T2R", "h_stereo": "T2R_S"})
            for path, c in ((d / "eval_mix", "MIX"), (d / f"eval_{old.lower()}", old), (out / name / s / f"eval_{new}", "NEW")):
                e = rd(path).rename(columns={"height_pred_m": c, "h_stereo": c + "_S"})
                p = p.merge(e[["instance", c] + ([c + "_S"] if c != "MIX" else [])], on="instance")
            w = np.clip((p.T2R - 15) / 5, 0, 1)
            p["K2"] = (1 - w) * p.T2R + w * p.MIX
            p = p.merge(pd.read_csv(d / "tree_tops.csv")[["tree_id", "x", "y"]], on="tree_id", how="left")
            p["site"] = lg.nearest_site(p.x.mean(), p.y.mean(), sites) if name == "lgia" else s
            p["series"] = s
            p["tree_id"] = s + ":" + p.tree_id.astype(str)
            parts.append(p)
        P = pd.concat(parts, ignore_index=True)
        P["phys"] = fd.physical_ids(P)
        c2 = ["K2", "T2R", "T2R_S", old, old + "_S", "NEW", "NEW_S"]
        T = P.groupby("phys").agg(h=("height_m", "mean"), site=("site", "first"), **{c: (c, "mean") for c in c2}).reset_index()
        T.to_csv(out / f"{name}_trees.csv", index=False)
        res[rid] = rule(T, "NEW", old, by="site" if name == "lgia" else None, thr=-0.03, fold_tol=0.3 if name == "lgia" else None)
        res[name] = {"all": desc(T, c2), "NEW_vs_K2": lg.paired(T, "NEW", "K2"), "NEW_S_vs_NEW": lg.paired(T, "NEW_S", "NEW"),
                     "NEW_S_vs_old_S": lg.paired(T, "NEW_S", old + "_S"),
                     "classes": {f"{lo}-{hi}": desc(g, c2) for lo, hi in lg.CLASSES if len(g := T[(T.h > lo) & (T.h <= hi)]) > 2}}
        if name == "lgia":
            res[name]["sites"] = {s: desc(g, c2) for s, g in T.groupby("site")}
    res["sha_after"] = {k: ff._sha(ROOT / v).upper() for k, v in (("t2r", ff.T2R), ("mix", ff.MIX), ("ft", FT), ("ft4", FT4))}
    json.dump(res, open(out / "yaw_644.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k.startswith("R-")}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "dev", "final", "decide"])
    ap.add_argument("--out", default="runs/ft_yaw_644")
    a = ap.parse_args(argv)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    {"build": build, "dev": dev, "final": final, "decide": decide}[a.cmd](out)


if __name__ == "__main__":
    main()
