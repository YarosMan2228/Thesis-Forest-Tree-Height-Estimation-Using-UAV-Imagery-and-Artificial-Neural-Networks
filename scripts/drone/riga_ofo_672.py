"""Journal 672 (exploratory): the own flights and all OFO plots in one fine-tuning.

Two models by the unchanged recipe configs/drone_finetune_t2r.yaml (start T2-R), each the data of an existing control
model plus the 624 OFO instances of the 30 plots (all into train; the validation split stays the own one, so the epoch
is chosen exactly as for the control):

    A : FINAL_Y  (three Riga sites, labels of journal 643) + OFO -> Uzvaras park, 306 trees; control FT-Y  (journal 644)
    B : FINAL4_Y (Riga + Uzvaras)                          + OFO -> LGIA forest sites, 352 trees; control FT4-Y (journal 644)

    build | train | evaluate | decide        .venv/Scripts/python scripts/drone/riga_ofo_672.py <cmd> --out runs/riga_ofo_672

Rule R-M (recorded before the run): the model with OFO is better than its control if RMSE(new) - RMSE(control) < -0.03 m
and the 95 % CI of the paired bootstrap over physical trees (10 000, seed 0) is below zero; on LGIA additionally no site
worse than the control by more than 0.3 m.  Both test sets were used for decisions before (journals 616-644), so the
result is exploratory.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_drone_test as fd  # noqa: E402
import lgia_drone_test as lg  # noqa: E402
import own_flight_finetune as ff  # noqa: E402
import retrain_yaw_644 as ry  # noqa: E402

ROOT = lg.ROOT
Y = ROOT / "runs/ft_yaw_644"
OFO_FOLDS = ROOT / "runs/ofo_ft_cv_669/folds.csv"
# variant -> (control data root, test name, series, old model tag, control eval tag)
VAR = {
    "A": ("FINAL_Y", "uzvaras", ["s02_50m", "s03_50m", "s14_50m", "s26_50m", "s34_50m"], "FT", "fty"),
    "B": ("FINAL4_Y", "lgia", ["s12_50m", "s22_51m", "s35_51m", "s52_48m"], "FT4", "ft4y"),
}
CONTROL_CK = {"A": Y / "FINAL_Y/model/best.pt", "B": Y / "FINAL4_Y/model/best.pt"}


def build(out: Path):
    plots = pd.read_csv(OFO_FOLDS, dtype={"plot": str})
    for v, (base_name, *_) in VAR.items():
        base, root = Y / base_name / "data", out / f"{base_name}_O" / "data"
        if (root / "index.csv").exists():
            continue
        root.mkdir(parents=True)
        shutil.copytree(base / "instances", root / "instances")
        parts = [pd.read_csv(base / "index.csv")]
        for row in plots.itertuples():
            ds = ROOT / row.prep / "dataset"
            idx = pd.read_csv(ds / "index.csv")
            dst = root / "instances" / f"ofo_{row.plot}"
            for inst in idx.instance:
                (dst / Path(inst).parent.name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(ds / inst, dst / Path(inst).parent.name / Path(inst).name)
            idx["instance"] = [f"instances/ofo_{row.plot}/{Path(i).parent.name}/{Path(i).name}" for i in idx.instance]
            idx["split"], idx["site"] = "train", "OFO"
            idx["plot_id"] = "OFO:" + str(row.plot)
            idx["tree_id"] = "ofo:" + idx.tree_id.astype(str)
            parts.append(idx)
        index = pd.concat(parts, ignore_index=True)
        index.to_csv(root / "index.csv", index=False)
        meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
        meta.update(n=len(index), split_counts=index.split.value_counts().to_dict(), split_source="scripts/drone/riga_ofo_672.py (journal 672)",
                    added="OFO, 30 plots of runs/ofo_ft_cv_669/folds.csv, all into train (3 m pre-shift as built)")
        (root / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(v, base_name + "_O", index.groupby(["site", "split"]).size().to_dict(), flush=True)


def _shas() -> dict:
    return {k: ff._sha(p).upper() for k, p in (("t2r", ROOT / ff.T2R), ("mix", ROOT / ff.MIX), ("ft", ROOT / ry.FT), ("ft4", ROOT / ry.FT4),
                                               ("fty", CONTROL_CK["A"]), ("ft4y", CONTROL_CK["B"]))}


def train(out: Path):
    sha = {"before": _shas()}
    for v, (base_name, *_) in VAR.items():
        d = out / f"{base_name}_O"
        ry.train_one(d / "data", d / "model", d / "train.log")
        sha[v] = ff._sha(d / "model" / "best.pt").upper()
    sha["after"] = _shas()
    assert sha["before"] == sha["after"], "a frozen checkpoint changed"
    json.dump(sha, open(out / "sha256.json", "w"), indent=1)


def evaluate(out: Path):
    for v, (base_name, name, series, _, _) in VAR.items():
        for s in series:
            ry.eval_one(out / f"{base_name}_O" / "model" / "best.pt", ROOT / ry.RL / name / s / "ds_gsd010", out / name / s / "eval_new")
        print(v, name, "evaluated", flush=True)


def decide(out: Path):
    res = {}
    sites = pd.read_csv(lg.SITES)[["id", "x", "y"]]
    rd = lambda p: pd.read_csv(Path(p) / "test_pair_predictions.csv")  # noqa: E731
    for v, (base_name, name, series, old, ctrl) in VAR.items():
        parts = []
        for s in series:
            d = ROOT / ry.RL / name / s
            p = rd(d / "eval_t2r")[["instance", "tree_id", "height_m", "height_pred_m", "h_stereo"]].rename(
                columns={"height_pred_m": "T2R", "h_stereo": "T2R_S"})
            for path, c in ((d / "eval_mix", "MIX"), (d / f"eval_{old.lower()}", old), (Y / name / s / f"eval_{ctrl}", "CTRL"),
                            (out / name / s / "eval_new", "NEW")):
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
        cols = ["K2", "T2R", "T2R_S", old, old + "_S", "CTRL", "CTRL_S", "NEW", "NEW_S"]
        T = P.groupby("phys").agg(h=("height_m", "mean"), site=("site", "first"), **{c: (c, "mean") for c in cols}).reset_index()
        T.to_csv(out / f"{name}_trees.csv", index=False)
        by, tol = ("site", 0.3) if name == "lgia" else (None, None)
        res[f"R-M_{v}_{name}_NEW_vs_CTRL"] = ry.rule(T, "NEW", "CTRL", by=by, thr=-0.03, fold_tol=tol)
        mae = {c: round(float((T[c] - T.h).abs().mean()), 2) for c in cols}
        res[name] = {"all": ry.desc(T, cols), "mae": mae, "NEW_vs_" + old: lg.paired(T, "NEW", old), "NEW_vs_K2": lg.paired(T, "NEW", "K2"),
                     "NEW_S_vs_NEW": lg.paired(T, "NEW_S", "NEW"), "NEW_S_vs_CTRL_S": lg.paired(T, "NEW_S", "CTRL_S"),
                     "classes": {f"{lo}-{hi}": ry.desc(g, cols) for lo, hi in lg.CLASSES if len(g := T[(T.h > lo) & (T.h <= hi)]) > 2}}
        if name == "lgia":
            res[name]["sites"] = {s: ry.desc(g, cols) for s, g in T.groupby("site")}
    json.dump(res, open(out / "riga_ofo_672.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "train", "evaluate", "decide"])
    ap.add_argument("--out", default="runs/riga_ofo_672")
    a = ap.parse_args(argv)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    {"build": build, "train": train, "evaluate": evaluate, "decide": decide}[a.cmd](out)


if __name__ == "__main__":
    main()
