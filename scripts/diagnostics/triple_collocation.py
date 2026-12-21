"""Triple collocation of the model, the lidar label and the field height on the matched NIWO crowns (brief 25.09, B.4;
method recorded in journal 403 before the computation).

For each seed, on the crowns that have a prediction: M = model, L = lidar label, F = field height.  s2_XY is the variance of
X - Y over the crowns (ddof 0, i.e. RMSE^2 - bias^2); sigma2_M = (s2_ML + s2_MF - s2_LF) / 2 and cyclically;
sigma = sqrt(max(sigma2, 0)).  Bootstrap over crowns: 10 000 draws, seed 20260925, 95 % percentile interval, per seed and
for the mean over the seeds (the same crowns are drawn for every seed).  Output goes to a NEW folder.

    # per-crown files of the earlier analysis (old build, checks the numbers of section 7.6):
    .venv/Scripts/python scripts/diagnostics/triple_collocation.py --out runs/b4_triple_collocation/old_build \\
        --crowns runs/hybrid_multi5_final_s0/eval_analysis/field_NIWO.csv runs/hybrid_multi5_final_s1/eval_analysis/field_NIWO.csv \\
                 runs/hybrid_multi5_final_s2/eval_analysis/field_NIWO.csv
    # crowns attached to a new evaluation (per-frame flight height):
    .venv/Scripts/python scripts/diagnostics/triple_collocation.py --out runs/b4_triple_collocation/hframe \\
        --runs runs/hybrid_multi5_final_s0 runs/hybrid_multi5_final_s1 runs/hybrid_multi5_final_s2 \\
        --root data/field_eval_hframe/NIWO --eval-dir eval_field_NIWO_hframe --matches data/neon/field/NIWO/matches_2019.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

PAIRS = {"M": ("ML", "MF", "LF"), "L": ("ML", "LF", "MF"), "F": ("MF", "LF", "ML")}  # sigma2_X = (a + b - c) / 2


def diff_var(x: np.ndarray, y: np.ndarray, axis=-1) -> np.ndarray:
    """Variance of x - y with ddof 0 (= RMSE^2 - bias^2)."""
    return np.var(np.asarray(x) - np.asarray(y), axis=axis)


def tc(m: np.ndarray, l: np.ndarray, f: np.ndarray, axis=-1) -> dict:
    """s2 of the three differences and the error variance of each source; works along ``axis`` (bootstrap draws)."""
    s2 = {"ML": diff_var(m, l, axis), "MF": diff_var(m, f, axis), "LF": diff_var(l, f, axis)}
    out = {f"s2_{k}": v for k, v in s2.items()}
    for src, (a, b, c) in PAIRS.items():
        out[f"sigma2_{src}"] = 0.5 * (s2[a] + s2[b] - s2[c])
        out[f"sigma_{src}"] = np.sqrt(np.maximum(out[f"sigma2_{src}"], 0.0))
    return out


def crown_table(tables: list[pd.DataFrame]) -> tuple[pd.DataFrame, np.ndarray]:
    """Crowns with a prediction in EVERY seed -> (label and field per crown, predictions (seeds, crowns))."""
    keep = None
    for t in tables:
        ids = set(t.loc[t.pred_height_m.notna(), "individualID"])
        keep = ids if keep is None else keep & ids
    base = tables[0][tables[0].individualID.isin(keep)].sort_values("individualID").reset_index(drop=True)
    preds = []
    for t in tables:
        s = t[t.individualID.isin(keep)].set_index("individualID").loc[base.individualID]
        if not np.allclose(s.label_height_m.to_numpy(), base.label_height_m.to_numpy()) or \
                not np.allclose(s.field_height_m.to_numpy(), base.field_height_m.to_numpy()):
            raise ValueError("label or field height differs between the seeds' crown tables")
        preds.append(s.pred_height_m.to_numpy(dtype=float))
    return base, np.stack(preds)


def bootstrap(base: pd.DataFrame, preds: np.ndarray, n: int = 10_000, seed: int = 20260925) -> dict:
    """Per-seed estimates and the mean over seeds, each with a 95 % percentile interval from resampling crowns."""
    l, f = base.label_height_m.to_numpy(float), base.field_height_m.to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(base), size=(n, len(base)))
    res = {"n_crowns": int(len(base)), "per_seed": [], "boot": n, "seed": seed}
    keys = ["s2_ML", "s2_MF", "s2_LF", "sigma2_M", "sigma2_L", "sigma2_F", "sigma_M", "sigma_L", "sigma_F"]
    draws = []
    for m in preds:
        point = {k: float(v) for k, v in tc(m, l, f).items()}
        b = tc(m[idx], l[idx], f[idx], axis=1)
        draws.append(b)
        point["ci95"] = {k: [float(np.percentile(b[k], 2.5)), float(np.percentile(b[k], 97.5))] for k in keys}
        point["rmse"] = {"ML": float(np.sqrt(np.mean((m - l) ** 2))), "MF": float(np.sqrt(np.mean((m - f) ** 2))),
                         "LF": float(np.sqrt(np.mean((l - f) ** 2)))}
        point["bias"] = {"ML": float(np.mean(m - l)), "MF": float(np.mean(m - f)), "LF": float(np.mean(l - f))}
        res["per_seed"].append(point)
    mean_point = {k: float(np.mean([p[k] for p in res["per_seed"]])) for k in keys}
    mean_point["ci95"] = {k: [float(np.percentile(np.mean([d[k] for d in draws], axis=0), q)) for q in (2.5, 97.5)] for k in keys}
    res["mean_over_seeds"] = mean_point
    return res


def attach(runs: list[str], root: str, eval_dir: str, matches: str) -> list[pd.DataFrame]:
    from field_heights import attach_predictions  # noqa: E402 - same matching as the earlier analysis (centroid, 0.5 m)
    mt = pd.read_csv(matches)
    return [attach_predictions(mt, Path(r), Path(root), eval_dir, ["train", "val", "test"]) for r in runs]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crowns", nargs="*", help="per-crown CSVs (field_<SITE>.csv of field_heights.py), one per seed")
    ap.add_argument("--runs", nargs="*", help="runs whose evaluation of --root is attached to the matched crowns")
    ap.add_argument("--root")
    ap.add_argument("--eval-dir")
    ap.add_argument("--matches")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20260925)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if bool(a.crowns) == bool(a.runs):
        raise SystemExit("give either --crowns or --runs (with --root, --eval-dir, --matches)")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: choose a new folder (nothing is overwritten)")
    tables = [pd.read_csv(c) for c in a.crowns] if a.crowns else attach(a.runs, a.root, a.eval_dir, a.matches)
    base, preds = crown_table(tables)
    res = bootstrap(base, preds, a.boot, a.seed)
    res["sources"] = a.crowns or {"runs": a.runs, "root": a.root, "eval_dir": a.eval_dir, "matches": a.matches}
    out.mkdir(parents=True, exist_ok=True)
    rows = base[["individualID", "label_height_m", "field_height_m"]].copy()
    for i, p in enumerate(preds):
        rows[f"pred_{i}"] = p
    rows.to_csv(out / "crowns.csv", index=False)
    (out / "triple_collocation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    lines = ["| | s²_ML | s²_MF | s²_LF | σ_M (95 % CI) | σ_L (95 % CI) | σ_F (95 % CI) |", "|---|---|---|---|---|---|---|"]
    for name, p in [(f"seed {i}", s) for i, s in enumerate(res["per_seed"])] + [("mean", res["mean_over_seeds"])]:
        ci = p["ci95"]
        lines.append(f"| {name} | {p['s2_ML']:.2f} | {p['s2_MF']:.2f} | {p['s2_LF']:.2f} | "
                     + " | ".join(f"{p[f'sigma_{s}']:.2f} ({ci[f'sigma_{s}'][0]:.2f}–{ci[f'sigma_{s}'][1]:.2f})" for s in "MLF") + " |")
    (out / "triple_collocation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{res['n_crowns']} crowns")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
