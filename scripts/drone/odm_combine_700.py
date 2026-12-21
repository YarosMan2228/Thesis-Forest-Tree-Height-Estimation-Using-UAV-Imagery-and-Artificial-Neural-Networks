"""Combination of the fine-tuned network with photogrammetry, without training (journal 700, exploratory).

For a tree, o is the height from photogrammetry (P1 of journal 690: DSM - DTM of the ODM project of the series, maximum
within 2 m of the lidar tree top) and n the estimate of the network.  The family of rules, fixed in journal 700:

    C1      o if o >= 2 m, else n
    C2      (o + n) / 2 if o >= 2 m, else n
    C3-T    o if o >= 2 m and n < T, else n          T = 12, 15, 18 m

The rule is chosen on the three Riga training sites (266 trees; the network estimate of a tree comes from the
cross-validation model that did not see its site, runs/ft_yaw_644/dev_trees.csv) and then applied once to the stored
ODM models of the test series (runs/odm_690).  ODM, camera, registration and reading of the heights are those of
scripts/drone/odm_compare_690.py, frozen in journal 691.

    .venv/Scripts/python scripts/drone/odm_combine_700.py prepare    # frames of the training series -> runs/odm_700
    .venv/Scripts/python scripts/drone/odm_combine_700.py run        # ODM on the training series (Docker)
    .venv/Scripts/python scripts/drone/odm_combine_700.py measure    # heights of the training trees in the ODM models
    .venv/Scripts/python scripts/drone/odm_combine_700.py choose     # the rule, on the training trees only
    .venv/Scripts/python scripts/drone/odm_combine_700.py test       # rule R-C on the test sets, once
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import odm_compare_690 as oc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/odm_700"
CV = ROOT / "runs/ft_yaw_644/dev_trees.csv"
CROWN_M = 2.0
MARGIN = 0.03
SIMPLE_FIRST = ["C1", "C2", "C3-15", "C3-12", "C3-18"]
CLASSES = [(3, 10), (10, 15), (15, 20), (20, 99)]
# set -> series -> prefix of tree_id in the cross-validation table
DEV = {
    "kronvalda": dict(frames="data/drone_lv/2026-10-17_series/{s}", tops="runs/relabel_643/riga17", lidar="runs/own_flight_2026-10-17/lidar",
                      series={"A_35m": "park_35", "B_40m": "park_40", "C_50m": "park_50"}),
    "kipsala": dict(frames="data/drone_lv/2026-10-17_series/{s}", tops="runs/relabel_643/riga17", lidar="runs/own_flight_2026-10-17_kipsala/lidar",
                    series={"kipsala_50m": "kipsala_50"}),
    "mezaparks": dict(frames="runs/own_flight_2026-10-18_mezaparks/{s}/frames", tops="runs/relabel_643/mezaparks", lidar=None,
                      series={"s47_50m": "mez_s47", "s57_50m": "mez_s57"}),
}
READY = {("mezaparks", "s47_50m"): "runs/odm_690_cam/dev/s47_50m"}     # ODM model of journal 691, same settings
TEST = {"uzvaras": "FT_s0", "lgia": "FT4_s0"}


def rm(e):
    return float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))


# ----------------------------------------------------------------------------- the training series through odm_compare_690
def dev_table(name: str) -> pd.DataFrame:
    """The cross-validation trees of one training set with phys = '<series>:<tree_id>'."""
    cv = pd.read_csv(CV)
    pre, tid = cv.tree_id.str.split(":").str[0], cv.tree_id.str.split(":").str[1]
    back = {v: k for k, v in DEV[name]["series"].items()}
    t = cv[pre.isin(back)].copy()
    t["phys"] = [back[p] + ":" + i for p, i in zip(pre[t.index], tid[t.index])]
    return t[["phys", "h", "fold", "K2", "FT", "FTY"]].reset_index(drop=True)


def hook(name: str):
    """Make odm_compare_690 work on a training set: output folder, set description, lidar grid of the old flights."""
    D = DEV[name]
    oc.OUT = OUT
    (OUT / name).mkdir(parents=True, exist_ok=True)
    trees = OUT / name / "dev_trees.csv"
    dev_table(name).to_csv(trees, index=False)
    oc.SETS[name] = dict(base="", tops=D["tops"], trees=str(trees.relative_to(ROOT)), net="FT", series=list(D["series"]))

    def grid(_name: str, s: str) -> dict:
        if D["lidar"] is None:                       # one raster per series, as on the test flights
            oc.SETS[_name]["base"] = "runs/own_flight_2026-10-18_mezaparks"
            return ORIGINAL_GRID(_name, s)
        g = json.load(open(ROOT / D["lidar"] / "grid.json"))
        z = np.load(ROOT / D["lidar"] / "rasters.npz")
        assert z["dtm"].shape == (g["n"], g["n"]) and g["res"] == oc.of.RES
        return dict(dtm=z["dtm"].astype(np.float64), chm=z["chm"].astype(np.float64), x0=g["x0"], y1=g["y1"], res=g["res"], n=g["n"])

    oc.lidar_grid = grid


ORIGINAL_GRID = oc.lidar_grid


def prepare():
    for name, D in DEV.items():
        for s in D["series"]:
            dst = OUT / name / s
            if (name, s) in READY:
                if not (dst / "odm_dem" / "dsm.tif").exists():
                    shutil.copytree(ROOT / READY[(name, s)], dst, dirs_exist_ok=True)
                    for f in ("odm_trees.csv", "measure.json", "register.png"):
                        (dst / f).unlink(missing_ok=True)
                print(name, s, "ODM model of journal 691 copied", flush=True)
                continue
            src = ROOT / D["frames"].format(s=s)
            (dst / "images").mkdir(parents=True, exist_ok=True)
            for f in sorted(src.iterdir()):
                if f.suffix.lower() in (".jpg", ".jpeg") and not (dst / "images" / f.name).exists():
                    shutil.copy2(f, dst / "images" / f.name)
            print(name, s, len(list((dst / "images").iterdir())), "frames", flush=True)


def run():
    for name in DEV:
        hook(name)
        oc.run(name, fixed_camera=oc.FIXED_CAMERA)


def measure():
    for name in DEV:
        hook(name)
        t = dev_table(name)
        for s in DEV[name]["series"]:
            tops = pd.read_csv(ROOT / DEV[name]["tops"] / s / "tree_tops.csv").tree_id
            missing = set(t[t.phys.str.startswith(s + ":")].phys.str.split(":").str[1]) - set(tops)
            assert not missing, (name, s, sorted(missing)[:5])
        oc.measure(name)


# ----------------------------------------------------------------------------- rules
def combine(o, n) -> dict:
    o, n = np.asarray(o, float), np.asarray(n, float)
    crown = np.isfinite(o) & (o >= CROWN_M)
    oo = np.where(crown, o, n)
    out = {"C1": oo, "C2": np.where(crown, (o + n) / 2, n)}
    for T in (12, 15, 18):
        out[f"C3-{T}"] = np.where(crown & (n < T), o, n)
    return out


def describe(h, est) -> dict:
    h, e = np.asarray(h, float), np.asarray(est, float) - np.asarray(h, float)
    d = dict(n=int(len(h)), rmse=round(rm(e), 3), mae=round(float(np.abs(e).mean()), 3), bias=round(float(e.mean()), 3),
             within_10pct=round(float((np.abs(e) <= 0.1 * h).mean()), 4), classes={})
    for lo, hi in CLASSES:
        m = (h >= lo) & (h < hi)
        if m.any():
            d["classes"][f"{lo}-{hi}"] = dict(n=int(m.sum()), rmse=round(rm(e[m]), 3), bias=round(float(e[m].mean()), 3))
    return d


def dev_trees() -> pd.DataFrame:
    parts = []
    for name in DEV:
        hook(name)
        T, runs = oc.collect(name)
        T["set"] = name
        parts.append(T)
        (OUT / name / "runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    return pd.concat(parts, ignore_index=True)


def choose():
    T = dev_trees()
    assert len(T) == len(pd.read_csv(CV)), (len(T), len(pd.read_csv(CV)))
    rules = combine(T.P1_r2, T.FT)
    for k, v in rules.items():
        T[k] = v
    T.to_csv(OUT / "dev_trees_all.csv", index=False)
    res = dict(n=int(len(T)), no_odm_value=int(T.P1_r2.isna().sum()), odm_below_2m=int((T.P1_r2 < CROWN_M).sum()),
               network=describe(T.h, T.FT), K2=describe(T.h, T.K2),
               photogrammetry_alone=describe(T.h[T.P1_r2.notna()], T.P1_r2[T.P1_r2.notna()]),
               rules={k: describe(T.h, T[k]) for k in rules}, by_set={})
    for name, g in T.groupby("set"):
        res["by_set"][name] = dict(n=int(len(g)), network=round(rm(g.FT - g.h), 3), **{k: round(rm(g[k] - g.h), 3) for k in rules})
    best = min(res["rules"], key=lambda k: res["rules"][k]["rmse"])
    near = [k for k in SIMPLE_FIRST if res["rules"][k]["rmse"] - res["rules"][best]["rmse"] < MARGIN]
    chosen = near[0]
    gain = res["rules"][chosen]["rmse"] - res["network"]["rmse"]
    res.update(best=best, chosen=chosen, gain_vs_network=round(gain, 3), go=bool(gain < -MARGIN))
    (OUT / "dev_choice.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("rules", "by_set")}, indent=1))
    for k, v in res["rules"].items():
        print(f"{k:6s} rmse {v['rmse']:.3f} mae {v['mae']:.3f} bias {v['bias']:+.3f} within10 {v['within_10pct']:.3f}  " +
              "  ".join(f"{c}: {x['rmse']:.2f} ({x['bias']:+.2f}, n={x['n']})" for c, x in v["classes"].items()))
    for name, v in res["by_set"].items():
        print(name, v)


def test():
    choice = json.loads((OUT / "dev_choice.json").read_text(encoding="utf-8"))
    assert choice["go"], "no rule of the family was better than the network on the training trees: the test is not run"
    chosen = choice["chosen"]
    res = dict(chosen=chosen, sets={})
    for name, net in TEST.items():
        T = pd.read_csv(ROOT / f"runs/odm_690/{name}/trees.csv")
        rules = combine(T.P1_r2, T[net])
        for k, v in rules.items():
            T[k] = v
        T.to_csv(OUT / f"test_{name}_trees.csv", index=False)
        d = oc.two_sided(T, chosen, net)
        r = dict(n=int(len(T)), network=describe(T.h, T[net]), photogrammetry=describe(T.h, T.P1_r2), combination=describe(T.h, T[chosen]),
                 diff=d["diff"], ci=d["ci"], met=bool(d["diff"] < -MARGIN and d["ci"][1] < 0),
                 vs_photogrammetry=oc.two_sided(T, chosen, "P1_r2"),
                 share_from_photogrammetry=round(float((T[chosen] != T[net]).mean()), 3),
                 not_chosen={k: dict(rmse=round(rm(T[k] - T.h), 3), **{x: oc.two_sided(T, k, net)[x] for x in ("diff", "ci")}) for k in rules if k != chosen},
                 units=[])
        col = "site" if name == "lgia" else None
        for u, g in (T.groupby(col) if col else [(name, T)]):
            r["units"].append(dict(unit=str(u), n=int(len(g)), mean_ref=round(float(g.h.mean()), 2),
                                   network=round(float((g[net].mean() - g.h.mean()) / g.h.mean()), 4),
                                   combination=round(float((g[chosen].mean() - g.h.mean()) / g.h.mean()), 4)))
        res["sets"][name] = r
        print(name, "| network", r["network"]["rmse"], "| photogrammetry", r["photogrammetry"]["rmse"], "| combination", r["combination"]["rmse"],
              "| diff", r["diff"], r["ci"], "| R-C met:", r["met"])
    res["helps"] = bool(all(v["met"] for v in res["sets"].values()))
    (OUT / "test_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("helps on both sets:", res["helps"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"prepare": prepare, "run": run, "measure": measure, "choose": choose, "test": test}[sys.argv[1]]()
