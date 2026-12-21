"""Final own-drone test R-T (journals 600-602): the frozen candidate fine-tuned on the Riga flights against K2 and T2-R
zero-shot, on a new site whose trees were never labelled before.

    prepare  : own_flight.prepare with every top already labelled on 17-18.10 (and tops within 3 m) left out
    (inspect <out>/<series>/crops_*.jpg, write <out>/<series>/visual_check.csv: crop_idx,tree_id,visual)
    evaluate : own_flight.evaluate (T2-R, weight mix, K2) + the candidate on the same pairs; SHA256 of the candidate checked
    decide   : rule R-T (paired bootstrap over trees, all series pooled; a top labelled in two series is one tree, journal 604)

    .venv/Scripts/python scripts/drone/final_drone_test.py prepare  --frames <raw folder> --las <tiles> --out runs/final_drone_test_<date>
    .venv/Scripts/python scripts/drone/final_drone_test.py evaluate --out runs/final_drone_test_<date>
    .venv/Scripts/python scripts/drone/final_drone_test.py decide   --out runs/final_drone_test_<date>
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
import own_flight as of  # noqa: E402

CANDIDATE = "runs/ft_own_riga_595/FINAL_all_sites/model/best.pt"
CANDIDATE_SHA256 = "26EB0F87546B86385827BCC471F82644D064556D25773D340D8F03CC3D68A642"
# (tree_tops.csv, labels.csv) of every earlier own-flight series
EARLIER = [
    ("runs/own_flight_2026-10-17_kipsala/lidar/tree_tops.csv", "runs/own_flight_2026-10-17_kipsala/kipsala_50m/labels.csv"),
    *[("runs/own_flight_2026-10-17/lidar/tree_tops.csv", f"runs/own_flight_2026-10-17/{s}/labels.csv") for s in ("A_35m", "B_40m", "C_50m")],
    *[(f"runs/own_flight_2026-10-18_mezaparks/{s}/tree_tops.csv", f"runs/own_flight_2026-10-18_mezaparks/{s}/labels.csv") for s in ("s47_50m", "s57_50m", "s64_50m")],
]


def earlier_labelled_tops(pairs=EARLIER) -> pd.DataFrame:
    parts = []
    for tops, labels in pairs:
        t, lab = pd.read_csv(tops), pd.read_csv(labels)
        parts.append(t[t.tree_id.isin(lab.tree_id)][["x", "y"]])
    return pd.concat(parts, ignore_index=True)


def rule_rt(trees: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> dict:
    """R-T: candidate confirmed if RMSE(FT) - RMSE(K2) < -0.03 m with the 95 % CI of the paired bootstrap below zero."""
    rm = lambda e: float(np.sqrt(np.mean(np.square(e))))  # noqa: E731
    e_f, e_k = (trees.FT - trees.h).values, (trees.K2 - trees.h).values
    rng = np.random.default_rng(seed)
    d = [rm(e_f[i]) - rm(e_k[i]) for i in (rng.integers(0, len(e_f), len(e_f)) for _ in range(n_boot))]
    diff, ci = rm(e_f) - rm(e_k), [float(v) for v in np.percentile(d, [2.5, 97.5])]
    return dict(n=len(trees), rmse_FT=round(rm(e_f), 3), rmse_K2=round(rm(e_k), 3), diff=round(diff, 3), ci=[round(v, 3) for v in ci],
                confirmed=bool(diff < -0.03 and ci[1] < 0))


def prepare(frames, las, out):
    return of.prepare(Path(frames), las, Path(out), used_tops=earlier_labelled_tops())


def evaluate(out: Path):
    sha = hashlib.sha256(Path(CANDIDATE).read_bytes()).hexdigest().upper()
    if sha != CANDIDATE_SHA256:
        raise RuntimeError(f"candidate SHA256 {sha} differs from its passport (docs/frozen_uav_checkpoint_ft_riga.md)")
    of.evaluate(out)
    for d in sorted(p for p in out.iterdir() if p.is_dir() and (p / "ds_gsd010").exists()):
        if "saved 0 instances" in (d / "build.log").read_text(errors="ignore") or (d / "eval_ft" / "test_pair_predictions.csv").exists():
            continue
        of._run(["-m", "treeheight", "evaluate-drone", "--checkpoint", CANDIDATE, "--data", str(d / "ds_gsd010"), "--split", "test",
                 "--z0-mode", "zero", "--out", str(d / "eval_ft")], d / "eval_ft.log")
        print(d.name, "candidate evaluated", flush=True)


def pair_table(d: Path) -> pd.DataFrame:
    """Pairs of one series with T2-R, mix, K2 and the candidate; tree_id prefixed by the series, x/y of its ALS top."""
    rd = lambda n: pd.read_csv(d / n / "test_pair_predictions.csv")  # noqa: E731
    a, b, f = rd("eval_t2r"), rd("eval_mix"), rd("eval_ft")
    p = a[["instance", "tree_id", "height_m", "height_pred_m"]].rename(columns={"height_pred_m": "T2R"})
    p = p.merge(b[["instance", "height_pred_m"]].rename(columns={"height_pred_m": "MIX"}), on="instance")
    p = p.merge(f[["instance", "height_pred_m"]].rename(columns={"height_pred_m": "FT"}), on="instance")
    w = np.clip((p.T2R - 15) / 5, 0, 1)
    p["K2"] = (1 - w) * p.T2R + w * p.MIX
    p = p.merge(pd.read_csv(d / "tree_tops.csv")[["tree_id", "x", "y"]], on="tree_id", how="left")
    if (d / "visual_check.csv").exists():
        v = pd.read_csv(d / "visual_check.csv")[["crop_idx", "visual"]]
        lab = pd.read_csv(d / "labels.csv").reset_index(drop=True)
        vis = lab.assign(crop_idx=lab.index).merge(v, on="crop_idx")
        p["visual"] = p.tree_id.map(dict(zip(vis.tree_id, vis.visual))).fillna("crown")
    p["tree_id"] = d.name + ":" + p.tree_id.astype(str)
    return p


def trees(p: pd.DataFrame, key: str = "tree_id") -> pd.DataFrame:
    """tree = mean of its pairs; a tree is 'crown' only if it was 'crown' in every series that labelled it."""
    agg = dict(h=("height_m", "mean"), K2=("K2", "mean"), T2R=("T2R", "mean"), FT=("FT", "mean"))
    t = p.groupby(key).agg(**agg).reset_index().rename(columns={key: "tree_id"})
    if "visual" in p:
        vis = p.groupby(key).visual.agg(lambda v: "crown" if (v == "crown").all() else v[v != "crown"].iloc[0])
        t["visual"] = t.tree_id.map(vis)
    return t


def tree_table(d: Path) -> pd.DataFrame:
    return trees(pair_table(d))


def physical_ids(p: pd.DataFrame, radius: float = 3.0) -> pd.Series:
    """journal 604: tops of different series closer than ``radius`` (the R-T 'same tree' distance) are one tree."""
    from scipy.spatial import cKDTree

    t = p.groupby("tree_id")[["x", "y"]].first()
    root = list(range(len(t)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]; i = root[i]
        return i
    for i, j in cKDTree(t.values).query_pairs(radius):
        root[find(i)] = find(j)
    first = {}
    ids = [first.setdefault(find(i), t.index[i]) for i in range(len(t))]
    return p.tree_id.map(dict(zip(t.index, ids)))


def decide(out: Path):
    rm = lambda e: float(np.sqrt(np.mean(np.square(e))))  # noqa: E731
    dirs = [d for d in sorted(out.iterdir()) if d.is_dir() and (d / "eval_ft" / "test_pair_predictions.csv").exists()]
    if not dirs:
        res = {"R-T": "no data: no series kept a pair (journal 600)"}
        json.dump(res, open(out / "final_test.json", "w"), indent=1); print(res); return res
    P = pd.concat([pair_table(d) for d in dirs], ignore_index=True)
    S = trees(P)                                             # one row per (series, top), as written in journal 603
    T = trees(P.assign(phys=physical_ids(P)), key="phys")    # one row per physical tree (journal 604): the main table
    S.to_csv(out / "final_test_trees_by_series.csv", index=False)
    T.to_csv(out / "final_test_trees.csv", index=False)
    res = {"R-T": rule_rt(T), "crown": rule_rt(T[T.get("visual", "crown") == "crown"]) if "visual" in T else None,
           "R-T_by_series": rule_rt(S),
           "constant": round(rm(T.h - T.h.mean()), 2), "T2R": round(rm(T.T2R - T.h), 2),
           "bias": {m: round(float((T[m] - T.h).mean()), 2) for m in ("K2", "T2R", "FT")},
           "r": {m: round(float(np.corrcoef(T[m], T.h)[0, 1]), 2) for m in ("K2", "T2R", "FT")}, "classes": {}}
    for lo, hi in [(3, 10), (10, 15), (15, 20), (20, 99)]:
        c = T[(T.h > lo) & (T.h <= hi)]
        if len(c) > 2:
            res["classes"][f"{lo}-{hi}"] = {m: dict(n=len(c), rmse=round(rm(c[m] - c.h), 2), bias=round(float((c[m] - c.h).mean()), 2)) for m in ("K2", "FT")}
    json.dump(res, open(out / "final_test.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--frames", required=True); p.add_argument("--las", nargs="+", required=True); p.add_argument("--out", required=True)
    for name in ("evaluate", "decide"):
        q = sub.add_parser(name); q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        return prepare(a.frames, a.las, a.out)
    return (evaluate if a.cmd == "evaluate" else decide)(Path(a.out))


if __name__ == "__main__":
    main()
