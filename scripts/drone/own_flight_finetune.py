"""Fine-tuning of T2-R on the author's own Riga flights, leave-one-site-out (journal 595, rule R-F).

    build   : one dataset root per fold (copies of the 12 m instances of six series; split = test for the held-out site,
              val for the `north` blocks of the training sites, train for the rest; labels judged `empty` on the frames
              are dropped from train/val; tree ids become `<series>:<id>`)
    train   : configs/drone_finetune_t2r.yaml with data.root / train.out_dir per fold
    evaluate: frozen T2-R, the 0.5 weight mix and the fine-tuned checkpoint on the test split of each fold
    decide  : R-F (paired bootstrap over trees, three folds pooled)

    .venv/Scripts/python scripts/drone/own_flight_finetune.py build    --out runs/ft_own_riga_595
    .venv/Scripts/python scripts/drone/own_flight_finetune.py train    --out runs/ft_own_riga_595
    .venv/Scripts/python scripts/drone/own_flight_finetune.py evaluate --out runs/ft_own_riga_595
    .venv/Scripts/python scripts/drone/own_flight_finetune.py decide   --out runs/ft_own_riga_595

    final4  : (journal 616) one model on all four own sites - the six series above and the five of the final test in
              Uzvaras park - for use; no test split exists any more, so it is never evaluated
    .venv/Scripts/python scripts/drone/own_flight_finetune.py final4   --out runs/ft_own_riga_616
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SERIES = {  # series -> (site, folder with ds_gsd010, labels.csv, visual_check)
    "kipsala_50": ("Kipsala", "runs/own_flight_2026-10-17_kipsala/kipsala_50m", "runs/own_flight_2026-10-17_kipsala/visual_check_before_predictions.csv"),
    "park_35": ("Kronvalda", "runs/own_flight_2026-10-17/A_35m", "runs/own_flight_2026-10-17/A_35m/visual_check.csv"),
    "park_40": ("Kronvalda", "runs/own_flight_2026-10-17/B_40m", "runs/own_flight_2026-10-17/B_40m/visual_check.csv"),
    "park_50": ("Kronvalda", "runs/own_flight_2026-10-17/C_50m", "runs/own_flight_2026-10-17/C_50m/visual_check.csv"),
    "mez_s47": ("Mezaparks", "runs/own_flight_2026-10-18_mezaparks/s47_50m", "runs/own_flight_2026-10-18_mezaparks/s47_50m/visual_check.csv"),
    "mez_s57": ("Mezaparks", "runs/own_flight_2026-10-18_mezaparks/s57_50m", "runs/own_flight_2026-10-18_mezaparks/s57_50m/visual_check.csv"),
}
FOLDS = {"F1_test_Kipsala": "Kipsala", "F2_test_Kronvalda": "Kronvalda", "F3_test_Mezaparks": "Mezaparks"}
_FT = "runs/final_drone_test_2026-10-19"
SERIES_UZVARAS = {f"uzv_{s}": ("Uzvaras", f"{_FT}/{s}_50m", f"{_FT}/{s}_50m/visual_check.csv") for s in ("s02", "s03", "s14", "s26", "s34")}
FINAL4 = "FINAL4_all_sites"
CONFIG = "configs/drone_finetune_t2r.yaml"
T2R, MIX = "runs/render_hybrid_tex_s0/best.pt", "runs/wise_tall_a050/best.pt"


def visual_by_tree(series: str, folder=None, vis=None) -> pd.Series:
    if folder is None:
        _, folder, vis = SERIES[series]
    lab = pd.read_csv(Path(folder) / "labels.csv").reset_index(drop=True)
    v = pd.read_csv(vis)
    v = v[["crop_idx", "visual"]].merge(lab.assign(crop_idx=lab.index)[["crop_idx", "tree_id"]], on="crop_idx")
    return v.set_index("tree_id").visual


def assign_split(row_site: str, plot: str, visual: str, test_site: str) -> str | None:
    """test for the held-out site (all labels); val/train elsewhere, without labels judged empty on the frames."""
    if row_site == test_site:
        return "test"
    if visual == "empty":
        return None
    return "val" if plot == "north" else "train"


def build(out: Path):
    for fold, test_site in FOLDS.items():
        build_fold(out / fold / "data", SERIES, test_site)


def build_fold(root: Path, series: dict, test_site: str | None):
    """One dataset root: copies of the instances of `series`; test_site None -> train/val only."""
    if (root / "index.csv").exists():
        return
    (root / "instances").mkdir(parents=True)
    parts, meta0 = [], None
    for s, (st, folder, vis_csv) in series.items():
        ds = Path(folder) / "ds_gsd010"
        idx = pd.read_csv(ds / "index.csv")
        vis = visual_by_tree(s, folder, vis_csv)
        idx["split"] = [assign_split(st, str(p), vis.get(t, "crown"), test_site) for p, t in zip(idx.plot_id, idx.tree_id)]
        idx = idx[idx.split.notna()].copy()
        dst = root / "instances" / s
        for inst in idx.instance:
            (dst / Path(inst).parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(ds / inst, dst / Path(inst).parent.name / Path(inst).name)
        idx["instance"] = [f"instances/{s}/{Path(i).parent.name}/{Path(i).name}" for i in idx.instance]
        idx["tree_id"] = s + ":" + idx.tree_id.astype(str)
        idx["site"] = st
        idx["plot_id"] = st + ":" + idx.plot_id.astype(str)  # blocks are spatial units of their own site
        parts.append(idx)
        meta0 = meta0 or json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    index = pd.concat(parts, ignore_index=True)
    index.to_csv(root / "index.csv", index=False)
    meta0.update(n=len(index), split_counts=index.split.value_counts().to_dict(), split_source="own_flight_finetune.py (journal 595/616)",
                 series=list(series), test_site=test_site, altitude_by_frame=None)
    (root / "meta.json").write_text(json.dumps(meta0, indent=1), encoding="utf-8")
    print(root, index.groupby(["site", "split"]).size().to_dict(), flush=True)


def _run(args, log: Path):
    with open(log, "w") as fh:
        subprocess.run([sys.executable, *args], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=True)


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def train(out: Path):
    before = _sha(T2R)
    for fold in FOLDS:
        od = out / fold / "model"
        if (od / "best.pt").exists():
            continue
        _run(["-m", "treeheight", "train", "--config", CONFIG, "--set", f"data.root={out / fold / 'data'}", f"train.out_dir={od}"], out / fold / "train.log")
        print(fold, "trained", flush=True)
    if _sha(T2R) != before:
        raise RuntimeError("the frozen T2-R checkpoint changed")
    (out / "t2r_sha256.txt").write_text(before)


def evaluate(out: Path):
    for fold in FOLDS:
        for tag, ck in (("t2r", T2R), ("mix", MIX), ("ft", str(out / fold / "model" / "best.pt"))):
            od = out / fold / f"eval_{tag}"
            if (od / "test_pair_predictions.csv").exists():
                continue
            _run(["-m", "treeheight", "evaluate-drone", "--checkpoint", ck, "--data", str(out / fold / "data"), "--split", "test",
                  "--z0-mode", "zero", "--out", str(od)], out / fold / f"eval_{tag}.log")
            print(fold, tag, "evaluated", flush=True)


def fold_trees(out: Path, fold: str) -> pd.DataFrame:
    rd = lambda t: pd.read_csv(out / fold / f"eval_{t}" / "test_pair_predictions.csv")  # noqa: E731
    a, b, f = rd("t2r"), rd("mix"), rd("ft")
    p = a[["instance", "tree_id", "height_m", "height_pred_m"]].rename(columns={"height_pred_m": "T2R"})
    p = p.merge(b[["instance", "height_pred_m"]].rename(columns={"height_pred_m": "MIX"}), on="instance")
    p = p.merge(f[["instance", "height_pred_m", "h_stereo", "h_app"]].rename(columns={"height_pred_m": "FT", "h_stereo": "FT_S", "h_app": "FT_APP"}), on="instance")
    w = np.clip((p.T2R - 15) / 5, 0, 1)
    p["K2"] = (1 - w) * p.T2R + w * p.MIX
    t = p.groupby("tree_id").agg(h=("height_m", "first"), K2=("K2", "mean"), T2R=("T2R", "mean"), FT=("FT", "mean"),
                                 FT_S=("FT_S", "mean"), FT_APP=("FT_APP", "mean"), n_pairs=("K2", "size")).reset_index()
    t["fold"] = fold
    t["series"] = t.tree_id.str.split(":").str[0]
    vis = pd.concat([visual_by_tree(s).rename(lambda i, s=s: f"{s}:{i}") for s in SERIES])
    t["visual"] = t.tree_id.map(vis).fillna("crown")
    return t


def decide(out: Path, n_boot: int = 10_000):
    rm = lambda e: float(np.sqrt(np.mean(np.square(e))))  # noqa: E731
    T = pd.concat([fold_trees(out, f) for f in FOLDS], ignore_index=True)
    T.to_csv(out / "test_trees.csv", index=False)
    rng = np.random.default_rng(0)

    def paired(t, a="FT", b="K2"):
        ea, eb = (t[a] - t.h).values, (t[b] - t.h).values
        d = [rm(ea[i]) - rm(eb[i]) for i in (rng.integers(0, len(ea), len(ea)) for _ in range(n_boot))]
        return round(rm(ea) - rm(eb), 3), [round(float(v), 3) for v in np.percentile(d, [2.5, 97.5])]

    res = {"pooled": {}, "folds": {}, "classes": {}}
    for name, t in [("all", T), ("crown", T[T.visual == "crown"])]:
        diff, ci = paired(t)
        res["pooled"][name] = dict(n=len(t), K2=round(rm(t.K2 - t.h), 2), T2R=round(rm(t.T2R - t.h), 2), FT=round(rm(t.FT - t.h), 2),
                                   bias_K2=round(float((t.K2 - t.h).mean()), 2), bias_FT=round(float((t.FT - t.h).mean()), 2),
                                   r_K2=round(float(np.corrcoef(t.K2, t.h)[0, 1]), 2), r_FT=round(float(np.corrcoef(t.FT, t.h)[0, 1]), 2),
                                   const=round(rm(t.h - t.h.mean()), 2), diff_FT_K2=diff, ci=ci)
    for f, t in T.groupby("fold"):
        res["folds"][f] = dict(n=len(t), K2=round(rm(t.K2 - t.h), 2), FT=round(rm(t.FT - t.h), 2), bias_K2=round(float((t.K2 - t.h).mean()), 2),
                               bias_FT=round(float((t.FT - t.h).mean()), 2), const=round(rm(t.h - t.h.mean()), 2))
    for lo, hi in [(3, 10), (10, 15), (15, 20), (20, 30)]:
        t = T[(T.h > lo) & (T.h <= hi)]
        if len(t) > 2:
            res["classes"][f"{lo}-{hi}"] = dict(n=len(t), K2=round(rm(t.K2 - t.h), 2), FT=round(rm(t.FT - t.h), 2),
                                               bias_K2=round(float((t.K2 - t.h).mean()), 2), bias_FT=round(float((t.FT - t.h).mean()), 2))
    p = res["pooled"]["all"]
    worst = max(v["FT"] - v["K2"] for v in res["folds"].values())
    res["R-F"] = dict(diff=p["diff_FT_K2"], ci=p["ci"], worst_fold_excess=round(worst, 2),
                      accepted=bool(p["diff_FT_K2"] < -0.03 and p["ci"][1] < 0 and worst <= 0.3))
    json.dump(res, open(out / "decision.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    return res


def final4(out: Path):
    """Journal 616: the recipe of journal 595 on all four sites (val = `north` blocks, labels judged empty dropped)."""
    od = out / FINAL4 / "model"
    if od.exists():
        raise SystemExit(f"{od} exists - nothing is overwritten")
    build_fold(out / FINAL4 / "data", {**SERIES, **SERIES_UZVARAS}, None)
    before = _sha(T2R)
    _run(["-m", "treeheight", "train", "--config", CONFIG, "--set", f"data.root={out / FINAL4 / 'data'}", f"train.out_dir={od}"], out / FINAL4 / "train.log")
    if _sha(T2R) != before:
        raise RuntimeError("the frozen T2-R checkpoint changed")
    (out / "t2r_sha256.txt").write_text(before)
    (out / FINAL4 / "model_sha256.txt").write_text(_sha(od / "best.pt").upper())
    print(FINAL4, "trained", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "train", "evaluate", "decide", "final4"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"build": build, "train": train, "evaluate": evaluate, "decide": decide, "final4": final4}[a.cmd](out)


if __name__ == "__main__":
    main()
