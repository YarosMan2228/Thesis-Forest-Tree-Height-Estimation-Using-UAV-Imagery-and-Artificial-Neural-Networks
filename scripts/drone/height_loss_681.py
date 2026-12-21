"""Journal 681 (exploratory): fine-tuning recipes that should not pull trees of 3-10 m towards the mean height.

The recipe configs/drone_finetune_t2r.yaml (start T2-R, seed 0) is re-run on the data of the two control models of
journal 644 with ONE change of the loss each:

    W : loss weights by height class (3-10, 10-15, 15-20, > 20 m), weight = N / (4 * n_class) of the training pairs
    L : BerHu on log1p(h) instead of h (relative error), loss.log_height_loss=true

    A : data FINAL_Y  (three Riga sites)  -> Uzvaras park, 306 trees; control FT-Y  (runs/ft_yaw_644/FINAL_Y)
    B : data FINAL4_Y (Riga + Uzvaras)    -> LGIA forest sites, 352 trees; control FT4-Y (runs/ft_yaw_644/FINAL4_Y)

    train | evaluate | decide        .venv/Scripts/python scripts/drone/height_loss_681.py <cmd> --out runs/height_loss_681

Rule R-H (recorded before the run), per arm and test set, against the control on the same physical trees:
    (a) trees of 3-10 m: RMSE(new) - RMSE(control) < -0.30 m, 95 % CI of the paired bootstrap (10 000, seed 0) below zero;
    (b) all trees:       RMSE(new) - RMSE(control) <= +0.03 m;
    (c) trees > 20 m:    RMSE(new) - RMSE(control) <= +0.30 m.
Both test sets were used for decisions before (journals 616-675), so the result is exploratory.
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
import retrain_yaw_644 as ry  # noqa: E402

ROOT = lg.ROOT
Y = ROOT / "runs/ft_yaw_644"
BINS = (10.0, 15.0, 20.0)
# data variant -> (control data root, test name, series, old model tag, control eval tag)
VAR = {
    "A": ("FINAL_Y", "uzvaras", ["s02_50m", "s03_50m", "s14_50m", "s26_50m", "s34_50m"], "FT", "fty"),
    "B": ("FINAL4_Y", "lgia", ["s12_50m", "s22_51m", "s35_51m", "s52_48m"], "FT4", "ft4y"),
}
ARMS = ("W", "L")
CONTROL_CK = {"A": Y / "FINAL_Y/model/best.pt", "B": Y / "FINAL4_Y/model/best.pt"}
LOW, TALL = (3.0, 10.0), (20.0, 99.0)
THR_LOW, TOL_ALL, TOL_TALL = -0.30, 0.03, 0.30


def class_weights(heights, bins=BINS) -> list[float]:
    """Balanced weights of the height classes: N / (K * n_class); a class without examples gets 1."""
    h = np.asarray(heights, dtype=float)
    idx = np.searchsorted(np.asarray(bins), h, side="left")     # as torch.bucketize in losses/berhu.py
    n = np.bincount(idx, minlength=len(bins) + 1)
    return [round(float(len(h) / (len(n) * c)), 3) if c else 1.0 for c in n]


def overrides(arm: str, data: Path) -> list[str]:
    if arm == "L":
        return ["loss.log_height_loss=true"]
    idx = pd.read_csv(data / "index.csv")
    w = class_weights(idx[idx.split == "train"].height_m)
    return [f"loss.height_weight_bins={list(BINS)}", f"loss.height_weights={w}"]


def _shas() -> dict:
    return {k: ff._sha(p).upper() for k, p in (("t2r", ROOT / ff.T2R), ("mix", ROOT / ff.MIX), ("ft", ROOT / ry.FT), ("ft4", ROOT / ry.FT4),
                                               ("fty", CONTROL_CK["A"]), ("ft4y", CONTROL_CK["B"]))}


def train(out: Path):
    sha = {"before": _shas(), "overrides": {}}
    for v, (base_name, *_) in VAR.items():
        data = Y / base_name / "data"
        for arm in ARMS:
            md = out / f"{base_name}_{arm}" / "model"
            ov = overrides(arm, data)
            sha["overrides"][f"{v}_{arm}"] = ov
            if not (md / "best.pt").exists() or not (md / "history.json").exists():
                md.parent.mkdir(parents=True, exist_ok=True)
                ff._run(["-m", "treeheight", "train", "--config", ff.CONFIG, "--set", f"data.root={data}", f"train.out_dir={md}", *ov],
                        md.parent / "train.log")
            sha[f"{v}_{arm}"] = ff._sha(md / "best.pt").upper()
            print(v, arm, ov, "trained", flush=True)
    sha["after"] = _shas()
    assert sha["before"] == sha["after"], "a frozen checkpoint changed"
    json.dump(sha, open(out / "sha256.json", "w"), indent=1)


def evaluate(out: Path):
    for v, (base_name, name, series, _, _) in VAR.items():
        for arm in ARMS:
            for s in series:
                ry.eval_one(out / f"{base_name}_{arm}" / "model" / "best.pt", ROOT / ry.RL / name / s / "ds_gsd010", out / name / s / f"eval_{arm}")
            print(v, arm, name, "evaluated", flush=True)


def rule_h(T: pd.DataFrame, new: str, ctrl: str) -> dict:
    """R-H: better on trees of 3-10 m, not worse overall, not much worse above 20 m."""
    low, tall = T[(T.h > LOW[0]) & (T.h <= LOW[1])], T[(T.h > TALL[0]) & (T.h <= TALL[1])]
    r = {"low": lg.paired(low, new, ctrl), "n_low": int(len(low)), "n_tall": int(len(tall)),
         "diff_all": round(lg.rm(T[new] - T.h) - lg.rm(T[ctrl] - T.h), 3),
         "diff_tall": round(lg.rm(tall[new] - tall.h) - lg.rm(tall[ctrl] - tall.h), 3) if len(tall) else None}
    a = r["low"]["diff"] < THR_LOW and r["low"]["ci"][1] < 0
    b = r["diff_all"] <= TOL_ALL
    c = r["diff_tall"] is None or r["diff_tall"] <= TOL_TALL
    r.update(a_low=bool(a), b_all=bool(b), c_tall=bool(c), accepted=bool(a and b and c))
    return r


def trees(out: Path, v: str) -> pd.DataFrame:
    _, name, series, old, ctrl = VAR[v]
    sites = pd.read_csv(lg.SITES)[["id", "x", "y"]]
    rd = lambda p: pd.read_csv(Path(p) / "test_pair_predictions.csv")  # noqa: E731
    parts = []
    for s in series:
        d = ROOT / ry.RL / name / s
        p = rd(d / "eval_t2r")[["instance", "tree_id", "height_m", "height_pred_m", "h_stereo"]].rename(
            columns={"height_pred_m": "T2R", "h_stereo": "T2R_S"})
        for path, c in ((d / "eval_mix", "MIX"), (d / f"eval_{old.lower()}", old), (Y / name / s / f"eval_{ctrl}", "CTRL"),
                        *((out / name / s / f"eval_{arm}", arm) for arm in ARMS)):
            e = rd(path).rename(columns={"height_pred_m": c, "h_stereo": c + "_S", "h_app": c + "_APP"})
            keep = [c] + [k for k in (c + "_S", c + "_APP") if k in e.columns and c != "MIX"]
            p = p.merge(e[["instance"] + keep], on="instance")
        w = np.clip((p.T2R - 15) / 5, 0, 1)
        p["K2"] = (1 - w) * p.T2R + w * p.MIX
        p = p.merge(pd.read_csv(d / "tree_tops.csv")[["tree_id", "x", "y"]], on="tree_id", how="left")
        p["site"] = lg.nearest_site(p.x.mean(), p.y.mean(), sites) if name == "lgia" else s
        p["series"] = s
        p["tree_id"] = s + ":" + p.tree_id.astype(str)
        parts.append(p)
    P = pd.concat(parts, ignore_index=True)
    P["phys"] = fd.physical_ids(P)
    cols = [c for c in P.columns if c.split("_")[0] in ("K2", "T2R", old, "CTRL", *ARMS) and c not in ("MIX",)]
    return P.groupby("phys").agg(h=("height_m", "mean"), site=("site", "first"), **{c: (c, "mean") for c in cols}).reset_index()


def decide(out: Path):
    res = {}
    for v, (_, name, _, old, _) in VAR.items():
        T = trees(out, v)
        T.to_csv(out / f"{name}_trees.csv", index=False)
        cols = [c for c in T.columns if c not in ("phys", "h", "site")]
        for arm in ARMS:
            res[f"R-H_{v}_{name}_{arm}_vs_CTRL"] = rule_h(T, arm, "CTRL")
        res[name] = {"all": ry.desc(T, cols), "mae": {c: round(float((T[c] - T.h).abs().mean()), 2) for c in cols},
                     "paired_all": {arm: lg.paired(T, arm, "CTRL") for arm in ARMS},
                     "paired_stereo": {arm: lg.paired(T, arm + "_S", "CTRL_S") for arm in ARMS},
                     "classes": {f"{lo}-{hi}": ry.desc(g, cols) for lo, hi in lg.CLASSES if len(g := T[(T.h > lo) & (T.h <= hi)]) > 2}}
        if name == "lgia":
            res[name]["sites"] = {s: ry.desc(g, cols) for s, g in T.groupby("site")}
    json.dump(res, open(out / "height_loss_681.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k.startswith("R-")}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "evaluate", "decide"])
    ap.add_argument("--out", default="runs/height_loss_681")
    a = ap.parse_args(argv)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    {"train": train, "evaluate": evaluate, "decide": decide}[a.cmd](out)


if __name__ == "__main__":
    main()
