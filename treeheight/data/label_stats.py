"""Label-only analyses of the NEON Tree Crowns CSVs (chapter 5 figures, tile split manifest, download plan,
crown-area allometry baseline for chapter 7).  One chunked pass over the CSVs, nothing is loaded whole.

Outputs of :func:`compute_label_stats` (``out_dir``):
    height_hist.csv     per site: counts of kept crowns in 0.5 m height bins
    score_hist.csv      per site: counts of all crowns in 0.02 score bins
    tiles.csv           per site and 1 km tile: crowns (raw / kept), mean and max height
    sample.csv          reservoir sample of kept crowns (site, tile, height, area, score) for allometry
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .crowns import load_crowns_csv  # noqa: F401  (kept for API symmetry)
from .split import assign_splits

HEIGHT_BINS = np.arange(0, 80.5, 0.5)
SCORE_BINS = np.arange(0, 1.0001, 0.02)


def _reservoir_update(res: np.ndarray, n_res: int, seen: int, rows: np.ndarray, cap: int, rng: np.random.Generator):
    """Vectorised Algorithm R: keep a uniform sample of ``cap`` rows over a stream. Returns (res, n_res, seen)."""
    m = len(rows)
    take = min(cap - n_res, m)
    if take > 0:
        res[n_res : n_res + take] = rows[:take]
        n_res += take
    rest = rows[take:]
    if len(rest):
        j = rng.integers(0, seen + take + np.arange(1, len(rest) + 1))
        repl = j < cap
        res[j[repl]] = rest[repl]
    return res, n_res, seen + m


def compute_label_stats(
    csv_paths,
    out_dir: str | Path,
    min_score: float = 0.5,
    min_h: float = 3.0,
    max_h: float = 60.0,
    sample_per_site: int = 200_000,
    chunksize: int = 1_000_000,
    seed: int = 0,
    log=print,
) -> dict[str, pd.DataFrame]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    height_rows, score_rows, tile_frames, samples = [], [], [], []
    for p in csv_paths:
        p = Path(p)
        site, year = p.stem.split("_")
        h_hist = np.zeros(len(HEIGHT_BINS) - 1, dtype=np.int64)
        s_hist = np.zeros(len(SCORE_BINS) - 1, dtype=np.int64)
        tile_acc: dict[str, list] = {}
        reservoir = None
        n_res = 0
        seen = 0
        for chunk in pd.read_csv(p, usecols=["score", "height", "area", "geo_index"], chunksize=chunksize):
            s_hist += np.histogram(chunk["score"].clip(0, 1), bins=SCORE_BINS)[0]
            keep = (chunk["score"] >= min_score) & chunk["height"].between(min_h, max_h)
            kept = chunk[keep]
            h_hist += np.histogram(kept["height"].clip(0, 80), bins=HEIGHT_BINS)[0]
            # per-tile aggregates
            g_raw = chunk.groupby("geo_index").size()
            g_kept = kept.groupby("geo_index")["height"].agg(["size", "sum", "max"])
            for t, n_raw in g_raw.items():
                acc = tile_acc.setdefault(str(t), [0, 0, 0.0, 0.0])
                acc[0] += int(n_raw)
                if t in g_kept.index:
                    row = g_kept.loc[t]
                    acc[1] += int(row["size"])
                    acc[2] += float(row["sum"])
                    acc[3] = max(acc[3], float(row["max"]))
            # reservoir sampling (Algorithm R, vectorised per chunk) of kept rows
            k = kept[["geo_index", "height", "area", "score"]].to_numpy(dtype=object)
            if len(k):
                if reservoir is None:
                    reservoir = np.empty((sample_per_site, 4), dtype=object)
                    n_res = 0
                reservoir, n_res, seen = _reservoir_update(reservoir, n_res, seen, k, sample_per_site, rng)
        height_rows.append(pd.Series(h_hist, index=[f"{b:.1f}" for b in HEIGHT_BINS[:-1]], name=f"{site}_{year}"))
        score_rows.append(pd.Series(s_hist, index=[f"{b:.2f}" for b in SCORE_BINS[:-1]], name=f"{site}_{year}"))
        tf = pd.DataFrame(
            [{"site": site, "year": int(year), "geo_index": t, "n_raw": a[0], "n_kept": a[1], "mean_h": (a[2] / a[1] if a[1] else np.nan), "max_h": a[3]} for t, a in tile_acc.items()]
        )
        tile_frames.append(tf)
        if reservoir is not None and n_res:
            sdf = pd.DataFrame(reservoir[:n_res], columns=["geo_index", "height", "area", "score"])
            sdf["height"] = sdf["height"].astype(float)
            sdf["area"] = sdf["area"].astype(float)
            sdf["score"] = sdf["score"].astype(float)
            sdf.insert(0, "year", int(year))
            sdf.insert(0, "site", site)
            samples.append(sdf)
        log(f"{site}_{year}: tiles={len(tf)} kept={int(h_hist.sum()):,} sample={0 if reservoir is None else n_res:,}")
    out = {
        "height_hist": pd.DataFrame(height_rows),
        "score_hist": pd.DataFrame(score_rows),
        "tiles": pd.concat(tile_frames, ignore_index=True),
        "sample": pd.concat(samples, ignore_index=True) if samples else pd.DataFrame(),
    }
    out["height_hist"].to_csv(out_dir / "height_hist.csv")
    out["score_hist"].to_csv(out_dir / "score_hist.csv")
    out["tiles"].to_csv(out_dir / "tiles.csv", index=False)
    out["sample"].to_csv(out_dir / "sample.csv", index=False)
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"min_score": min_score, "min_h": min_h, "max_h": max_h, "sample_per_site": sample_per_site, "files": [str(p) for p in csv_paths]}, f, indent=2)
    return out


# ------------------------------------------------------------------ derived products
def make_split_manifest(tiles: pd.DataFrame, sites, fractions=(0.7, 0.15, 0.15), seed: int = 42, min_kept: int = 50, force_test_sites=()) -> pd.DataFrame:
    """Plot-level (1 km tile) split per site, fixed once and reused by build-dataset (thesis 5.4.2)."""
    rows = []
    for site in sites:
        t = tiles[(tiles["site"] == site) & (tiles["n_kept"] >= min_kept)]
        if len(t) == 0:
            continue
        plots = t["geo_index"].astype(str).tolist()
        force = plots if site in set(force_test_sites) else ()
        s = assign_splits(plots, fractions, seed, force_test=force)
        for r in t.itertuples():
            rows.append({"site": site, "year": int(r.year), "geo_index": str(r.geo_index), "split": s[str(r.geo_index)], "n_kept": int(r.n_kept), "mean_h": r.mean_h, "max_h": r.max_h})
    return pd.DataFrame(rows)


def make_download_plan(manifest: pd.DataFrame, tiles_per_site: int = 12, mosaic_mb: float = 420.0) -> dict:
    """Tiles to fetch first for every site (most crowns per split), with a rough imagery volume estimate."""
    plan = {}
    for site, g in manifest.groupby("site"):
        sel = []
        for split, frac in (("train", 0.7), ("val", 0.15), ("test", 0.15)):
            n = max(1, int(round(tiles_per_site * frac)))
            sel += g[g["split"] == split].sort_values("n_kept", ascending=False).head(n)["geo_index"].tolist()
        plan[site] = {"year": int(g["year"].iloc[0]), "tiles": sel, "n_tiles": len(sel), "crowns": int(g[g["geo_index"].isin(sel)]["n_kept"].sum()), "mosaic_gb_estimate": round(len(sel) * mosaic_mb / 1000, 1), "l1_frames_gb_estimate": round(len(sel) * 4 * mosaic_mb / 1000, 1)}
    return plan


def allometry_baseline(sample: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Crown-area allometry  log h = a + b log(area)  fitted on train tiles, evaluated on test tiles, per site.

    This is the label-only baseline that needs no imagery at all (traditional approach mentioned in the
    literature review); the neural pipeline has to beat it clearly to be worthwhile.
    """
    from ..training.metrics import regression_metrics

    rows = []
    split_map = manifest.set_index(["site", "geo_index"])["split"].to_dict()
    for site, g in sample.groupby("site"):
        g = g.copy()
        g["split"] = [split_map.get((site, str(t)), None) for t in g["geo_index"]]
        tr = g[(g["split"] == "train") & (g["area"] > 0)]
        te = g[(g["split"] == "test") & (g["area"] > 0)]
        if len(tr) < 100 or len(te) < 50:
            continue
        x, y = np.log(tr["area"].to_numpy(float)), np.log(tr["height"].to_numpy(float))
        b, a = np.polyfit(x, y, 1)
        pred = np.exp(a + b * np.log(te["area"].to_numpy(float)))
        m = regression_metrics(pred, te["height"].to_numpy(float))
        const = regression_metrics(np.full(len(te), tr["height"].mean()), te["height"].to_numpy(float))
        rows.append({"site": site, "n_train": len(tr), "n_test": len(te), "a": a, "b": b, "rmse": m["rmse"], "mae": m["mae"], "bias": m["bias"], "r2": m["r2"], "rmse_mean_predictor": const["rmse"], "test_mean_h": m["ref_mean"]})
    return pd.DataFrame(rows)


def plot_label_stats(stats: dict[str, pd.DataFrame], sites, fig_dir: str | Path, selection: pd.DataFrame | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = []
    hh = stats["height_hist"]
    centres = np.array([float(c) for c in hh.columns]) + 0.25
    keys = [k for k in hh.index if k.split("_")[0] in set(sites)]
    n = len(keys)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.4 * nrow), sharex=True)
    for ax, k in zip(np.ravel(axes), keys):
        counts = hh.loc[k].to_numpy(float)
        ax.bar(centres, counts / max(counts.sum(), 1), width=0.5, color="tab:green")
        mean_h = float((centres * counts).sum() / max(counts.sum(), 1))
        ax.set_title(f"{k}  n={int(counts.sum()):,}  mean={mean_h:.1f} m", fontsize=8)
        ax.set_xlim(0, 60)
        ax.tick_params(labelsize=7)
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle("NEON crown height labels per site (score >= 0.5, 3-60 m)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out.append(fig_dir / "neon_height_distributions.png")
    fig.savefig(out[-1], dpi=130)
    plt.close(fig)

    sh = stats["score_hist"]
    sc = np.array([float(c) for c in sh.columns]) + 0.01
    fig, ax = plt.subplots(figsize=(6, 3.2))
    tot = sh.sum(axis=0).to_numpy(float)
    ax.bar(sc, tot / tot.sum(), width=0.02, color="tab:blue")
    ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set_xlabel("DeepForest confidence score")
    ax.set_ylabel("fraction of crowns")
    kept = tot[sc > 0.5].sum() / tot.sum()
    ax.set_title(f"All 37 site-years: {kept * 100:.0f} % of crowns have score >= 0.5")
    fig.tight_layout()
    out.append(fig_dir / "neon_score_distribution.png")
    fig.savefig(out[-1], dpi=130)
    plt.close(fig)

    s = stats["sample"]
    if len(s):
        pick = [x for x in ("HARV", "TALL", "TEAK", "WREF") if x in set(s["site"])] or list(s["site"].unique()[:4])
        fig, axes = plt.subplots(1, len(pick), figsize=(3.6 * len(pick), 3.4))
        for ax, site in zip(np.atleast_1d(axes), pick):
            g = s[(s["site"] == site) & (s["area"] > 0)].sample(min(40000, int((s["site"] == site).sum())), random_state=0)
            ax.hexbin(g["area"], g["height"], gridsize=45, bins="log", xscale="log", cmap="viridis")
            ax.set_xlabel("crown box area [m2]")
            ax.set_ylabel("height [m]")
            ax.set_title(site)
        fig.suptitle("Crown area vs lidar height (allometry baseline input)")
        fig.tight_layout()
        out.append(fig_dir / "neon_area_vs_height.png")
        fig.savefig(out[-1], dpi=130)
        plt.close(fig)
    return out
