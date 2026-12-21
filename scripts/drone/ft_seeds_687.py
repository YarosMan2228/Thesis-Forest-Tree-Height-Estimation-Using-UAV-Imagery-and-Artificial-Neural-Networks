"""Journal 687 (descriptive): seed spread of the two fine-tuned models of the own-flight tests.

FT  (runs/ft_own_riga_595/FINAL_all_sites, three Riga sites; final test in Uzvaras park, journals 597, 605) and
FT4 (runs/ft_own_riga_616/FINAL4_all_sites, four own sites; forest test on the LGIA sites, journals 616, 632) were each
trained once with seed 0.  Here the same recipe (configs/drone_finetune_t2r.yaml, start T2-R) on the same data roots is
repeated with seeds 1 and 2; nothing else changes.  The new models are evaluated on the trees of the thesis tables
(labels of journal 643, z0-mode zero) and compared with K2 and with each other exactly as in Tables 7.4 and 7.5.
No rule: the result only says how much the reported numbers move with the seed; the models of the thesis stay.

    train | evaluate | decide        .venv/Scripts/python scripts/drone/ft_seeds_687.py <cmd> --out runs/ft_seeds_687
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
MODELS = {"FT": "runs/ft_own_riga_595/FINAL_all_sites", "FT4": "runs/ft_own_riga_616/FINAL4_all_sites"}
SEEDS = (1, 2)
TESTS = {"uzvaras": (["s02_50m", "s03_50m", "s14_50m", "s26_50m", "s34_50m"], ("FT",)),
         "lgia": (["s12_50m", "s22_51m", "s35_51m", "s52_48m"], ("FT", "FT4"))}


def ck(m: str, seed: int, out: Path) -> Path:
    return ROOT / MODELS[m] / "model" / "best.pt" if seed == 0 else out / f"{m}_s{seed}" / "model" / "best.pt"


def train(out: Path):
    frozen = {k: ff._sha(ROOT / v / "model" / "best.pt") for k, v in MODELS.items()} | {"t2r": ff._sha(ROOT / ff.T2R)}
    for m, base in MODELS.items():
        for s in SEEDS:
            md = out / f"{m}_s{s}" / "model"
            if (md / "history.json").exists():
                continue
            md.mkdir(parents=True, exist_ok=True)
            ff._run(["-m", "treeheight", "train", "--config", ff.CONFIG, "--set", f"data.root={ROOT / base / 'data'}",
                     f"train.out_dir={md}", f"train.seed={s}"], md.parent / "train.log")
            print(m, s, "trained", flush=True)
    assert frozen == {k: ff._sha(ROOT / v / "model" / "best.pt") for k, v in MODELS.items()} | {"t2r": ff._sha(ROOT / ff.T2R)}
    json.dump({k: v.upper() for k, v in frozen.items()} | {f"{m}_s{s}": ff._sha(ck(m, s, out)).upper() for m in MODELS for s in SEEDS},
              open(out / "sha256.json", "w"), indent=1)


def evaluate(out: Path):
    for name, (series, models) in TESTS.items():
        for m in models:
            for s in SEEDS:
                for se in series:
                    ry.eval_one(ck(m, s, out), ROOT / ry.RL / name / se / "ds_gsd010", out / name / se / f"eval_{m.lower()}_s{s}")
        print(name, "evaluated", flush=True)


def trees(out: Path, name: str) -> pd.DataFrame:
    series, models = TESTS[name]
    sites = pd.read_csv(lg.SITES)[["id", "x", "y"]]
    rd = lambda p: pd.read_csv(Path(p) / "test_pair_predictions.csv")  # noqa: E731
    parts = []
    for se in series:
        d = ROOT / ry.RL / name / se
        p = rd(d / "eval_t2r")[["instance", "tree_id", "height_m", "height_pred_m"]].rename(columns={"height_pred_m": "T2R"})
        srcs = [(d / "eval_mix", "MIX")]
        for m in models:
            srcs.append((d / f"eval_{m.lower()}", f"{m}_s0"))
            srcs += [(out / name / se / f"eval_{m.lower()}_s{s}", f"{m}_s{s}") for s in SEEDS]
        for path, c in srcs:
            e = rd(path).rename(columns={"height_pred_m": c, "h_stereo": c + "_S"})
            p = p.merge(e[["instance", c] + ([c + "_S"] if c != "MIX" else [])], on="instance")
        w = np.clip((p.T2R - 15) / 5, 0, 1)
        p["K2"] = (1 - w) * p.T2R + w * p.MIX
        p = p.merge(pd.read_csv(d / "tree_tops.csv")[["tree_id", "x", "y"]], on="tree_id", how="left")
        p["site"] = lg.nearest_site(p.x.mean(), p.y.mean(), sites) if name == "lgia" else se
        p["tree_id"] = se + ":" + p.tree_id.astype(str)
        parts.append(p)
    P = pd.concat(parts, ignore_index=True)
    P["phys"] = fd.physical_ids(P)
    cols = [c for c in P.columns if c == "K2" or any(c.startswith(m + "_s") for m in models)]
    return P.groupby("phys").agg(h=("height_m", "mean"), site=("site", "first"), **{c: (c, "mean") for c in cols}).reset_index()


def decide(out: Path):
    res = {}
    for name, (_, models) in TESTS.items():
        T = trees(out, name)
        T.to_csv(out / f"{name}_trees.csv", index=False)
        r = {"n": int(len(T)), "K2": {"rmse": round(lg.rm(T.K2 - T.h), 3), "mae": round(float((T.K2 - T.h).abs().mean()), 3)}}
        for m in models:
            per = {}
            for s in (0, *SEEDS):
                c = f"{m}_s{s}"
                e = T[c] - T.h
                per[s] = {"rmse": round(lg.rm(e), 3), "mae": round(float(e.abs().mean()), 3), "bias": round(float(e.mean()), 3),
                          "stereo_rmse": round(lg.rm(T[c + "_S"] - T.h), 3), "vs_K2": lg.paired(T, c, "K2"),
                          "classes": {f"{lo}-{hi}": round(lg.rm(g[c] - g.h), 2) for lo, hi in lg.CLASSES if len(g := T[(T.h > lo) & (T.h <= hi)]) > 2}}
                if m == "FT4":
                    per[s]["vs_FT_same_seed"] = lg.paired(T, c, f"FT_s{s}")
            rm = [per[s]["rmse"] for s in per]
            r[m] = {"seeds": per, "rmse_mean": round(float(np.mean(rm)), 3), "rmse_sd": round(float(np.std(rm, ddof=1)), 3),
                    "mae_mean": round(float(np.mean([per[s]["mae"] for s in per])), 3)}
            T[f"{m}_ens"] = T[[f"{m}_s{s}" for s in (0, *SEEDS)]].mean(axis=1)
            r[m]["ensemble3"] = {"rmse": round(lg.rm(T[f"{m}_ens"] - T.h), 3), "vs_s0": lg.paired(T, f"{m}_ens", f"{m}_s0")}
        res[name] = r
    json.dump(res, open(out / "ft_seeds_687.json", "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "evaluate", "decide"])
    ap.add_argument("--out", default="runs/ft_seeds_687")
    a = ap.parse_args(argv)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    {"train": train, "evaluate": evaluate, "decide": decide}[a.cmd](out)


if __name__ == "__main__":
    main()
