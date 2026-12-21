"""Bootstrap over test tiles (brief 25.09, B.5; method recorded in journal 397 before the run).

The test split has few tiles, and trees on one tile share terrain, species and illumination, so the uncertainty of the RMSE
for a NEW stand comes from resampling tiles, not trees.  Each draw resamples the tiles with replacement; the RMSE of every
run (seed) is computed on the instances (and, separately, on the trees) of the drawn tiles, and the mean over the runs is
the statistic.  10 000 draws, seed 20260925, 95 % percentile interval.  Output goes to a NEW folder.

    .venv/Scripts/python scripts/diagnostics/tile_bootstrap.py --runs runs/hybrid_multi5_final_s0 runs/hybrid_multi5_final_s1 \
        runs/hybrid_multi5_final_s2 --index data/neon_multi5_bl/index.csv --out runs/b5_tile_bootstrap
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def per_tile_sums(pred: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per tile: sum of squared errors and count, over instances (by='instance') or trees (by='tree')."""
    if by == "tree":
        pred = pred.groupby(["plot_id", "tree_id"], as_index=False).agg(height_m=("height_m", "first"), height_pred_m=("height_pred_m", "mean"))
    e2 = (pred["height_pred_m"] - pred["height_m"]) ** 2
    return pd.DataFrame({"plot_id": pred["plot_id"], "e2": e2}).groupby("plot_id").agg(sse=("e2", "sum"), n=("e2", "size"))


def bootstrap(tables: list[pd.DataFrame], n_draws: int = 10_000, seed: int = 20260925) -> tuple[float, np.ndarray]:
    """RMSE averaged over runs on the full set and its bootstrap distribution over resampled tiles."""
    tiles = sorted(set.intersection(*(set(t.index) for t in tables)))
    sse = np.stack([t.loc[tiles, "sse"].to_numpy() for t in tables])      # (runs, tiles)
    n = np.stack([t.loc[tiles, "n"].to_numpy() for t in tables])
    full = float(np.mean(np.sqrt(sse.sum(1) / n.sum(1))))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(tiles), size=(n_draws, len(tiles)))
    s = sse[:, draws].sum(-1)                                             # (runs, draws)
    c = n[:, draws].sum(-1)
    return full, np.sqrt(s / c).mean(0)


def load_predictions(path: Path, idx: pd.DataFrame) -> pd.DataFrame:
    """Predictions joined with the index on instance.  Newer evaluation outputs carry tree_id and pair_rank themselves
    (audit results-code F4 of journal 447): they are dropped before the join, after checking that they agree."""
    p = pd.read_csv(path)
    if "tree_id" in p.columns:
        chk = p[["instance", "tree_id"]].merge(idx[["instance", "tree_id"]], on="instance", suffixes=("", "_index"))
        bad = chk.tree_id.astype(str) != chk.tree_id_index.astype(str)
        if bad.any():
            raise ValueError(f"{path}: tree_id differs from the index for {int(bad.sum())} instances")
    p = p.drop(columns=["plot_id", "tree_id", "pair_rank"], errors="ignore")
    return p.merge(idx, on="instance")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--eval-dir", default="eval")
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20260925)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty (nothing is overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(a.index, usecols=["instance", "tree_id", "plot_id"])
    res = {"runs": a.runs, "split": a.split, "draws": a.draws, "seed": a.seed}
    for by in ("instance", "tree"):
        tables = []
        for r in a.runs:
            p = load_predictions(Path(r) / a.eval_dir / f"{a.split}_predictions.csv", idx)
            tables.append(per_tile_sums(p, by))
        full, dist = bootstrap(tables, a.draws, a.seed)
        lo, hi = np.percentile(dist, [2.5, 97.5])
        res[by] = {"rmse_mean_over_runs": full, "ci95": [float(lo), float(hi)], "n_tiles": int(len(tables[0])),
                   "boot_sd": float(dist.std(ddof=1))}
    (out / "tile_bootstrap.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
