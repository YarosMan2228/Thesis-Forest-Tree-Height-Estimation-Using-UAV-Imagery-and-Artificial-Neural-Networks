"""Fine-tuning on the OFO plots with plot-wise cross-validation (journal 669, rules R-O1..R-O3).

Question of the committee (pre-defence 19.11.2026) and of the author: does training on real drone photographs with
field-measured heights help?  The 30 plots of the frozen OFO check (runs/ofo_test0929b_t2r_zero_compare, 459 trees) are
both the only such data and the test, so every tree is estimated by a model that never saw its plot.

    folds    : the fold of every plot, fixed before any training (plots sorted by number of trees, largest first, each put
               into the fold with the fewest trees so far) -> <out>/folds.csv
    build    : one dataset root per fold; instances copied unchanged (3 m pre-shift, as in the frozen check);
               plots of fold k -> test, of fold k+1 -> val (choice of the epoch), the other three folds -> train
    smoke    : one epoch on fold 1 into <out>/smoke, no test evaluation (checks that the chain runs)
    train    : configs/drone_finetune_t2r.yaml unchanged (start T2-R), one model per fold; SHA256 of T2-R before and after
    evaluate : the fold model and the frozen T2-R on the test split of every fold (evaluate-drone, z0-mode zero)
    decide   : the rules on the trees of the five folds pooled -> <out>/decision.json, <out>/test_trees.csv

    .venv/Scripts/python scripts/ofo/finetune_cv.py folds|build|smoke|train|evaluate|decide --out runs/ofo_ft_cv_669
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as cmp  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FROZEN_COMPARE = ROOT / "runs/ofo_test0929b_t2r_zero_compare"
T2R = "runs/render_hybrid_tex_s0/best.pt"
CONFIG = "configs/drone_finetune_t2r.yaml"
N_FOLDS = 5
FOLD_EXCESS_M = 0.3
CLASSES = ((3, 10), (10, 15), (15, 20), (20, 99))


def prep_dirs() -> list[Path]:
    """prepare_mission.py folders of the 30 plots of the frozen check, in the order of that run."""
    argv = json.loads((FROZEN_COMPARE / "run_meta.json").read_text(encoding="utf-8"))["argv"]
    flags = [i for i, a in enumerate(argv) if a.startswith("--")]
    i = argv.index("--prep")
    j = min([f for f in flags if f > i] + [len(argv)])
    return [ROOT / p for p in argv[i + 1:j]]


def plot_name(prep: Path) -> str:
    return prep.name.split("_")[1]


def folds(out: Path) -> pd.DataFrame:
    f = out / "folds.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"plot": str})
    rows = []
    for p in prep_dirs():
        idx = pd.read_csv(p / "dataset" / "index.csv")
        rows.append({"plot": plot_name(p), "prep": p.relative_to(ROOT).as_posix(), "trees": idx.tree_id.nunique(), "instances": len(idx)})
    t = pd.DataFrame(rows).sort_values(["trees", "plot"], ascending=[False, True]).reset_index(drop=True)
    load, fold = [0] * N_FOLDS, []
    for n in t.trees:
        k = int(np.argmin(load))  # first of the smallest
        fold.append(k + 1)
        load[k] += int(n)
    t["fold"] = fold
    t.to_csv(f, index=False)
    print(t.groupby("fold").agg(plots=("plot", "size"), trees=("trees", "sum"), instances=("instances", "sum")).to_string(), flush=True)
    return t


def build(out: Path):
    t = folds(out)
    for k in range(1, N_FOLDS + 1):
        root = out / f"F{k}" / "data"
        if (root / "index.csv").exists():
            continue
        (root / "instances").mkdir(parents=True)
        val_fold = k % N_FOLDS + 1
        parts, meta0 = [], None
        for row in t.itertuples():
            ds = ROOT / row.prep / "dataset"
            idx = pd.read_csv(ds / "index.csv")
            idx["split"] = "test" if row.fold == k else "val" if row.fold == val_fold else "train"
            dst = root / "instances" / row.plot
            for inst in idx.instance:
                (dst / Path(inst).parent.name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(ds / inst, dst / Path(inst).parent.name / Path(inst).name)
            idx["instance"] = [f"instances/{row.plot}/{Path(i).parent.name}/{Path(i).name}" for i in idx.instance]
            parts.append(idx)
            meta0 = meta0 or json.loads((ds / "meta.json").read_text(encoding="utf-8"))
        index = pd.concat(parts, ignore_index=True)
        index.to_csv(root / "index.csv", index=False)
        meta0.update(n=len(index), split_counts=index.split.value_counts().to_dict(), split_source="scripts/ofo/finetune_cv.py (journal 669)",
                     test_fold=k, val_fold=val_fold, altitude_by_frame=None)
        (root / "meta.json").write_text(json.dumps(meta0, indent=1), encoding="utf-8")
        print(f"F{k}", index.split.value_counts().to_dict(), "trees", index.groupby("split").tree_id.nunique().to_dict(), flush=True)


def _run(args, log: Path):
    with open(log, "w") as fh:
        subprocess.run([sys.executable, *args], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, check=True)


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(ROOT / p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def smoke(out: Path):
    od = out / "smoke"
    od.mkdir(exist_ok=True)
    _run(["-m", "treeheight", "train", "--config", CONFIG, "--set", f"data.root={out / 'F1' / 'data'}", f"train.out_dir={od / 'model'}",
          "train.epochs=1"], od / "train.log")
    print("smoke ok:", (od / "model" / "best.pt").exists(), flush=True)


def train(out: Path):
    sha = {"t2r_before": _sha(T2R)}
    for k in range(1, N_FOLDS + 1):
        od = out / f"F{k}" / "model"
        if not (od / "best.pt").exists():
            _run(["-m", "treeheight", "train", "--config", CONFIG, "--set", f"data.root={out / f'F{k}' / 'data'}", f"train.out_dir={od}"],
                 out / f"F{k}" / "train.log")
        sha[f"F{k}"] = _sha(od / "best.pt")
        print(f"F{k} trained", flush=True)
    sha["t2r_after"] = _sha(T2R)
    assert sha["t2r_before"] == sha["t2r_after"], "the frozen T2-R changed"
    json.dump(sha, open(out / "sha256.json", "w"), indent=1)


def evaluate(out: Path):
    for k in range(1, N_FOLDS + 1):
        for tag, ck in (("t2r", T2R), ("ft", str(out / f"F{k}" / "model" / "best.pt"))):
            od = out / f"F{k}" / f"eval_{tag}"
            if (od / "test_pair_predictions.csv").exists():
                continue
            _run(["-m", "treeheight", "evaluate-drone", "--checkpoint", ck, "--data", str(out / f"F{k}" / "data"), "--split", "test",
                  "--z0-mode", "zero", "--out", str(od)], out / f"F{k}" / f"eval_{tag}.log")
            print(f"F{k}", tag, "evaluated", flush=True)


def decide(out: Path):
    t = folds(out)
    parts = []
    for k in range(1, N_FOLDS + 1):
        a = cmp.tree_table([out / f"F{k}" / "eval_t2r" / "test_pair_predictions.csv"]).rename(columns={"height_pred_m": "T2R"})
        b = cmp.tree_table([out / f"F{k}" / "eval_ft" / "test_pair_predictions.csv"]).rename(
            columns={"height_pred_m": "FT", "h_stereo": "FT_S", "h_app": "FT_A", "alpha": "FT_alpha"})
        m = a[["tree_id", "height_m", "T2R", "n_pairs", "plot_id"]].merge(b[["tree_id", "FT", "FT_S", "FT_A", "FT_alpha"]], on="tree_id")
        m["fold"] = k
        # the constant a forester would have without any model: the mean field height of the training plots of this fold
        tr = pd.read_csv(out / f"F{k}" / "data" / "index.csv")
        m["CONST"] = float(tr[tr.split == "train"].drop_duplicates("tree_id").height_m.mean())
        parts.append(m)
    T = pd.concat(parts, ignore_index=True)
    assert T.tree_id.is_unique, "a tree appears in two folds"
    chm = pd.concat([pd.read_csv(ROOT / p / "labels_detail.csv")[["tree_id", "chm_max_m"]] for p in t.prep], ignore_index=True)
    T = T.merge(chm.drop_duplicates("tree_id"), on="tree_id", how="left")
    T.to_csv(out / "test_trees.csv", index=False)

    h = T.height_m.to_numpy()
    res = {"n_trees": int(len(T)), "n_plots": int(T.plot_id.nunique()),
           "describe": {m: cmp.metrics(T[m].to_numpy(), h) for m in ("T2R", "FT", "FT_S", "FT_A", "CONST")}}
    r1 = cmp.paired_decision(T.T2R.to_numpy(), T.FT.to_numpy(), h)  # d = RMSE(T2R) - RMSE(FT); positive: FT more accurate
    per_fold = {}
    for k, g in T.groupby("fold"):
        per_fold[f"F{k}"] = {"n": int(len(g)), "plots": int(g.plot_id.nunique()),
                             **{m: round(cmp.metrics(g[m].to_numpy(), g.height_m.to_numpy())["rmse"], 3) for m in ("T2R", "FT", "FT_S", "CONST")},
                             "bias_T2R": round(float((g.T2R - g.height_m).mean()), 2), "bias_FT": round(float((g.FT - g.height_m).mean()), 2)}
    worst = max(v["FT"] - v["T2R"] for v in per_fold.values())
    res["R-O1_FT_vs_frozen"] = {**r1, "worst_fold_excess_m": round(worst, 3), "fold_limit_m": FOLD_EXCESS_M,
                                "accepted": bool(r1["verdict_for_b"] == "better" and worst <= FOLD_EXCESS_M)}
    # the same difference with whole plots resampled (trees of one plot are not independent): descriptive
    rng = np.random.default_rng(cmp.SEED)
    plots = T.plot_id.to_numpy()
    groups = [np.flatnonzero(plots == p) for p in np.unique(plots)]
    e0, e1 = T.T2R.to_numpy() - h, T.FT.to_numpy() - h
    d = []
    for _ in range(cmp.N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        d.append(np.sqrt(np.mean(e0[idx] ** 2)) - np.sqrt(np.mean(e1[idx] ** 2)))
    res["R-O1_plot_bootstrap_ci95"] = cmp.interval(np.asarray(d))
    C = T[T.chm_max_m.notna()]
    hc = C.height_m.to_numpy()
    res["R-O2_FT_vs_photogrammetry"] = {"n": int(len(C)), "CHM": cmp.metrics(C.chm_max_m.to_numpy(), hc), "FT": cmp.metrics(C.FT.to_numpy(), hc),
                                        "T2R": cmp.metrics(C.T2R.to_numpy(), hc),
                                        **cmp.paired_decision(C.chm_max_m.to_numpy(), C.FT.to_numpy(), hc)}
    res["R-O3_stereo_vs_fused"] = cmp.paired_decision(T.FT.to_numpy(), T.FT_S.to_numpy(), h)
    res["folds"] = per_fold
    res["classes"] = {f"{lo}-{hi}": {"n": int(len(c)), **{m: {"rmse": round(cmp.metrics(c[m].to_numpy(), c.height_m.to_numpy())["rmse"], 2),
                                                               "bias": round(float((c[m] - c.height_m).mean()), 2)} for m in ("T2R", "FT", "FT_S")}}
                      for lo, hi in CLASSES if len(c := T[(T.height_m > lo) & (T.height_m <= hi)]) > 2}
    res["alpha_mean_FT"] = float(T.FT_alpha.mean())
    json.dump(res, open(out / "decision.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["folds", "build", "smoke", "train", "evaluate", "decide"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = (ROOT / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"folds": folds, "build": build, "smoke": smoke, "train": train, "evaluate": evaluate, "decide": decide}[a.cmd](out)


if __name__ == "__main__":
    main()
