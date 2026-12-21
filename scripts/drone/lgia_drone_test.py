"""Drone test on the LGIA sites (rule R-L, journal 627; relief handling journal 631).

    prepare  : own_flight.prepare --terrain on the purchased LGIA LAS (tiles picked from runs/lgia_fieldsite_625/tiles.json
               around the photos when --las is not given): series, tops, labels, take-off elevation and the ground plane
               of every frame (camera height = H + z_takeoff - plane), crop sheets for the visual check
    (inspect <out>/<series>/crops_*.jpg, write <out>/<series>/visual_check.csv: crop_idx,visual = crown | edge | empty)
    evaluate : SHA256 of the four frozen checkpoints before and after; own_flight.evaluate (T2-R, weight mix) + FT and FT4
               on the same pairs (z0-mode zero)
    decide   : R-L on physical trees (tops < 3 m apart in different series are one tree, journal 604), all labels:
               (1) FT vs K2 confirmed if RMSE(FT) - RMSE(K2) < -0.03 m and the 95 % CI of the paired bootstrap (10000,
               seed 0) < 0; (2) FT4 replaces FT only on the same condition against FT; n < 30 -> descriptive only; no pair
               -> 'no data'.  Descriptive: constant, T2-R, mix, crowns, classes, per site, relief-corrected heights.

    .venv/Scripts/python scripts/drone/lgia_drone_test.py prepare  --frames <raw folder> --out runs/lgia_drone_test_<date>
    .venv/Scripts/python scripts/drone/lgia_drone_test.py evaluate --out runs/lgia_drone_test_<date>
    .venv/Scripts/python scripts/drone/lgia_drone_test.py decide   --out runs/lgia_drone_test_<date>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_drone_test as fd  # noqa: E402
import own_flight as of  # noqa: E402

ROOT = of.ROOT
CHECKPOINTS = {  # name: (path, SHA256) - docs/model_lineage.md, journal 627
    "T2R": (of.T2R, "1ED17A5572A010A695C250F8D629F9FC8E0B7646C447104331BCF3083406365A"),
    "MIX": (of.MIX, "C7CE16086695128DBAF2E9AE8191F16A3A45FD7A95A75C06B60287901AFCCF16"),
    "FT": (fd.CANDIDATE, fd.CANDIDATE_SHA256),
    "FT4": ("runs/ft_own_riga_616/FINAL4_all_sites/model/best.pt", "F59052DAF1EDD518F689E3BCFF7E83542876C2D97095651DE7D4B473DB67524C"),
}
TILES = ROOT / "runs/lgia_fieldsite_625/tiles.json"
SITES = ROOT / "configs/lgia_sites_named.csv"
LAS_DIR = Path("B:/Yaroslav_Bilianivskyi/LIDAR_LAS")
N_MIN, MARGIN = 30, -0.03
CLASSES = [(3, 10), (10, 15), (15, 20), (20, 99)]
MODELS = ("K2", "T2R", "MIX", "FT", "FT4")


def rm(e) -> float:
    return float(np.sqrt(np.mean(np.square(e))))


def check_sha(log: dict, when: str):
    for name, (path, sha) in CHECKPOINTS.items():
        got = hashlib.sha256((ROOT / path).read_bytes()).hexdigest().upper()
        log.setdefault(name, {})[when] = got[:16]
        if got != sha:
            raise RuntimeError(f"{name} {path}: SHA256 {got} differs from its passport {sha}")


def tiles_around(xs, ys, pad=200.0, tiles_json=TILES, las_dir=LAS_DIR):
    tiles = json.load(open(tiles_json, encoding="utf-8"))
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    return [str(las_dir / f"{t['tile']}.las") for t in tiles if t["x0"] < x1 and t["x1"] > x0 and t["y0"] < y1 and t["y1"] > y0]


def prepare(frames, out, las=None):
    frames, out = Path(frames), Path(out)
    if not las:
        fr = of.read_frames(frames).dropna(subset=["x", "y"])
        las = tiles_around(fr.x, fr.y)
        print(f"{len(las)} LAS tiles around the photos:", ", ".join(Path(p).stem for p in las), flush=True)
    return of.prepare(frames, las, out, terrain=True)


def evaluate(out: Path):
    sha = {}
    check_sha(sha, "before")
    of.evaluate(out)
    for d in sorted(p for p in out.iterdir() if p.is_dir() and (p / "ds_gsd010").exists()):
        if "saved 0 instances" in (d / "build.log").read_text(errors="ignore"):
            continue
        for tag in ("FT", "FT4"):
            if (d / f"eval_{tag.lower()}" / "test_pair_predictions.csv").exists():
                continue
            of._run(["-m", "treeheight", "evaluate-drone", "--checkpoint", CHECKPOINTS[tag][0], "--data", str(d / "ds_gsd010"), "--split", "test",
                     "--z0-mode", "zero", "--out", str(d / f"eval_{tag.lower()}")], d / f"eval_{tag.lower()}.log")
        print(d.name, "FT and FT4 evaluated", flush=True)
    check_sha(sha, "after")
    json.dump(sha, open(out / "model_sha.json", "w"), indent=1)


def nearest_site(x: float, y: float, sites: pd.DataFrame) -> str:
    d = np.hypot(sites.x - x, sites.y - y)
    return str(sites.id.iloc[int(np.argmin(d))]) if len(sites) else ""


def pair_table(d: Path, sites: pd.DataFrame | None = None) -> pd.DataFrame:
    """pairs of one series: T2-R, mix, K2, FT, FT4; x/y of the ALS top, visual label, site, relief residual r."""
    rd = lambda n: pd.read_csv(d / n / "test_pair_predictions.csv")  # noqa: E731
    p = rd("eval_t2r")[["instance", "tree_id", "height_m", "height_pred_m"]].rename(columns={"height_pred_m": "T2R"})
    for tag in ("mix", "ft", "ft4"):
        p = p.merge(rd(f"eval_{tag}")[["instance", "height_pred_m"]].rename(columns={"height_pred_m": tag.upper()}), on="instance")
    w = np.clip((p.T2R - 15) / 5, 0, 1)
    p["K2"] = (1 - w) * p.T2R + w * p.MIX
    p = p.merge(pd.read_csv(d / "tree_tops.csv")[["tree_id", "x", "y"]], on="tree_id", how="left")
    if (d / "label_terrain.csv").exists():
        p = p.merge(pd.read_csv(d / "label_terrain.csv")[["tree_id", "r_m"]], on="tree_id", how="left")
    if (d / "visual_check.csv").exists():
        v = pd.read_csv(d / "visual_check.csv")[["crop_idx", "visual"]]
        lab = pd.read_csv(d / "labels.csv").reset_index(drop=True)
        vis = lab.assign(crop_idx=lab.index).merge(v, on="crop_idx")
        p["visual"] = p.tree_id.map(dict(zip(vis.tree_id, vis.visual))).fillna("crown")
    p["site"] = nearest_site(p.x.mean(), p.y.mean(), sites) if sites is not None and len(p) else ""
    p["series"] = d.name
    p["tree_id"] = d.name + ":" + p.tree_id.astype(str)
    return p


def trees(p: pd.DataFrame, key: str = "tree_id") -> pd.DataFrame:
    agg = dict(h=("height_m", "mean"), site=("site", "first"), **{m: (m, "mean") for m in MODELS})
    if "r_m" in p:
        agg["r_m"] = ("r_m", "mean")
    t = p.groupby(key).agg(**agg).reset_index().rename(columns={key: "tree_id"})
    if "visual" in p:
        vis = p.groupby(key).visual.agg(lambda v: "crown" if (v == "crown").all() else v[v != "crown"].iloc[0])
        t["visual"] = t.tree_id.map(vis)
    return t


def paired(t: pd.DataFrame, a: str, b: str, n_boot: int = 10_000, seed: int = 0) -> dict:
    """RMSE(a) - RMSE(b) with the 95 % CI of the paired bootstrap over trees; 'better' only if diff < -0.03 and CI < 0."""
    if len(t) == 0:
        return {"n": 0, "verdict": "no data"}
    e_a, e_b = (t[a] - t.h).values, (t[b] - t.h).values
    rng = np.random.default_rng(seed)
    bs = [rm(e_a[i]) - rm(e_b[i]) for i in (rng.integers(0, len(e_a), len(e_a)) for _ in range(n_boot))]
    diff, ci = rm(e_a) - rm(e_b), [float(v) for v in np.percentile(bs, [2.5, 97.5])]
    better = bool(diff < MARGIN and ci[1] < 0)
    verdict = "descriptive only (n < 30)" if len(t) < N_MIN else (f"{a} better" if better else f"{a} not better")
    return {"n": int(len(t)), f"rmse_{a}": round(rm(e_a), 3), f"rmse_{b}": round(rm(e_b), 3), "diff": round(diff, 3),
            "ci": [round(v, 3) for v in ci], "better": better if len(t) >= N_MIN else None, "verdict": verdict}


def describe(t: pd.DataFrame) -> dict:
    o = {"n": int(len(t)), "ref_mean": round(float(t.h.mean()), 2), "constant": round(rm(t.h - t.h.mean()), 2)}
    for m in MODELS:
        e = t[m] - t.h
        o[m] = {"rmse": round(rm(e), 2), "bias": round(float(e.mean()), 2),
                "r": round(float(np.corrcoef(t[m], t.h)[0, 1]), 2) if len(t) > 2 else None}
    return o


def decide(out: Path):
    dirs = [d for d in sorted(out.iterdir()) if d.is_dir() and (d / "eval_ft4" / "test_pair_predictions.csv").exists()]
    if not dirs:
        res = {"rule1_FT_vs_K2": {"n": 0, "verdict": "no data"}, "rule2_FT4_vs_FT": {"n": 0, "verdict": "no data"}}
        json.dump(res, open(out / "lgia_test.json", "w"), indent=1); print(res); return res
    sites = pd.read_csv(SITES)[["id", "x", "y"]]
    P = pd.concat([pair_table(d, sites) for d in dirs], ignore_index=True)
    T = trees(P.assign(phys=fd.physical_ids(P)), key="phys")
    T.to_csv(out / "lgia_test_trees.csv", index=False)
    r1, r2 = paired(T, "FT", "K2"), paired(T, "FT4", "FT")
    res = {"rule1_FT_vs_K2": r1, "rule2_FT4_vs_FT": r2,
           "model_for_use": "FT4" if r2.get("better") else "FT",
           "all": describe(T), "crown": describe(T[T.visual == "crown"]) if "visual" in T else None,
           "classes": {f"{lo}-{hi}": describe(c) for lo, hi in CLASSES if len(c := T[(T.h > lo) & (T.h <= hi)]) > 2},
           "sites": {s: describe(g) for s, g in T.groupby("site") if len(g) > 2}}
    if "r_m" in T and T.r_m.notna().any():  # descriptive: z0-mode zero measures from the frame's ground plane
        c = T.dropna(subset=["r_m"])
        res["relief"] = {"r_rms_m": round(rm(c.r_m), 2), "r_mean_m": round(float(c.r_m.mean()), 2),
                         "rmse_minus_r": {m: round(rm(c[m] - c.r_m - c.h), 2) for m in MODELS}}
    json.dump(res, open(out / "lgia_test.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("rule1_FT_vs_K2", "rule2_FT4_vs_FT", "model_for_use")}, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--frames", required=True); p.add_argument("--out", required=True)
    p.add_argument("--las", nargs="*", default=None, help="LAS tiles (default: LGIA tiles within 200 m of the photos)")
    for name in ("evaluate", "decide"):
        sub.add_parser(name).add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        return prepare(a.frames, a.out, a.las)
    return (evaluate if a.cmd == "evaluate" else decide)(Path(a.out))


if __name__ == "__main__":
    main()
