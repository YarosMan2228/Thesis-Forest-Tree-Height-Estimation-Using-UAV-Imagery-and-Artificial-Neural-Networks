"""Chapter-7 figures from saved run artefacts only (no GPU) - journal 215; docs/work_plan.md section 6, figures 11, 13, 17, 21 and
the English redraws of 19 (gate) and 20 (confidence).  English labels (the thesis text is English); every figure carries a footnote
with its data source; 300 dpi PNG into docs/figures/.

    .venv/Scripts/python scripts/make_figures.py [--runs runs] [--out docs/figures]

Sources: runs/<run>/metrics.csv (fig 11); runs/hybrid_multi5_final_s0/eval/test_metrics.json per_height_bin / per_site (fig 13);
runs/*/eval*/test_metrics.json, eval_multipair/test_multipair.json, eval_niwo/*_metrics.json, runs/baselines_multi5/baselines.json
(fig 17); runs/hybrid_multi5_final_s0/eval_analysis/second_frame_ablation_neon_multi5_bl_test.csv (fig 21, also the per-tree alpha of
fig 19); runs/hybrid_multi5_a4/eval_analysis/confidence_{curve,calibration}.csv (fig 20).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "figure.dpi": 100})
COL = {"hybrid": "#1f77b4", "app": "#ff7f0e", "stereo": "#2ca02c", "base": "#7f7f7f", "oracle": "#9467bd", "random": "#bcbd22"}


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def overall(p: Path) -> dict | None:
    j = load(p)
    return j["overall"] if j else None


def pooled(parts: list[dict | None]) -> dict | None:
    parts = [m for m in parts if m]
    if not parts:
        return None
    n = sum(m["n"] for m in parts)
    return {"n": n, "rmse": math.sqrt(sum(m["n"] * m["rmse"] ** 2 for m in parts) / n), "bias": sum(m["n"] * m["bias"] for m in parts) / n}


def footnote(fig, text: str) -> None:
    fig.text(0.01, 0.005, "Source: " + text, fontsize=6.5, color="#555555", ha="left", va="bottom")


def rmse(e) -> float:
    e = np.asarray(e, float)
    return float(np.sqrt(np.mean(e ** 2)))


def fig11_training_curves(runs: Path, out: Path, name: str = "fig11_training_curves.png") -> Path:
    names = [("hybrid_multi5_v1", "hybrid v1 (base, 6 ep)"), ("hybrid_multi5_ctrl", "control (fine-tune, 3 ep)"),
             ("hybrid_multi5_final_s0", "final recipe, seed 0"), ("hybrid_multi5_final_s1", "final recipe, seed 1"),
             ("hybrid_multi5_final_s2", "final recipe, seed 2")]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for run, label in names:
        p = runs / run / "metrics.csv"
        if not p.exists():
            continue
        m = pd.read_csv(p)
        ax[0].plot(m.epoch, m.val_rmse, marker="o", ms=3, label=label)
        b = int(m.val_rmse.idxmin())
        ax[0].plot(m.epoch[b], m.val_rmse[b], marker="*", ms=11, color=ax[0].lines[-1].get_color())
        ax[1].plot(m.epoch, m.val_bias, marker="o", ms=3, label=label)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("validation RMSE, m"); ax[0].set_title("Validation RMSE per epoch (star = best.pt)")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation bias, m"); ax[1].set_title("Validation bias per epoch"); ax[1].axhline(0, color="k", lw=0.5)
    ax[0].legend(); ax[0].grid(alpha=0.3); ax[1].grid(alpha=0.3)
    fig.tight_layout(); f = out / name; fig.savefig(f, dpi=300, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    return f


def fig_learning_curves(runs: Path, out: Path, name: str = "fig_learning_curves_668.png") -> Path:
    """Training and validation curves of the three final runs (remark of the pre-defence committee, journal 668):
    left, the height loss on the training data and on the validation data per epoch; right, the validation error in
    metres (RMSE and MAE); the star marks the epoch whose weights were saved."""
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    cols = ["#1f77b4", "#2ca02c", "#d62728"]
    for s, c in zip((0, 1, 2), cols):
        m = pd.read_csv(runs / f"hybrid_multi5_final_s{s}" / "metrics.csv")
        ax[0].plot(m.epoch, m.train_height, marker="o", ms=3, color=c, label=f"training, seed {s}")
        ax[0].plot(m.epoch, m.val_loss_height, marker="s", ms=3, ls="--", color=c, label=f"validation, seed {s}")
        ax[1].plot(m.epoch, m.val_rmse, marker="o", ms=3, color=c, label=f"RMSE, seed {s}")
        ax[1].plot(m.epoch, m.val_mae, marker="s", ms=3, ls="--", color=c, label=f"MAE, seed {s}")
        b = int(m.val_rmse.idxmin())
        ax[1].plot(m.epoch[b], m.val_rmse[b], marker="*", ms=12, color=c)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("height loss (BerHu)"); ax[0].set_title("Loss on training and validation data")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation error, m"); ax[1].set_title("Validation RMSE and MAE (star = saved weights)")
    for a_ in ax:
        a_.set_xticks(range(1, 7)); a_.grid(alpha=0.3); a_.legend(fontsize=7, ncol=2)
    fig.tight_layout(); f = out / name; fig.savefig(f, dpi=300, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    return f


def fig13_error_by_bin_and_site(runs: Path, out: Path, run: str = "hybrid_multi5_final_s0") -> Path:
    j = load(runs / run / "eval/test_metrics.json")
    bins = pd.DataFrame(j["per_height_bin"]); sites = pd.DataFrame(j["per_site"])
    bins["lo"] = [float(b.split(",")[0].strip("(")) for b in bins.height_bin]
    bins = bins.sort_values("lo").reset_index(drop=True)
    labels = [b.replace("(-0.001, 5.0]", "< 5").replace("(", "").replace("]", "").replace(", ", "–") for b in bins.height_bin]
    labels = [("> 30" if l.startswith("30.0") else l) for l in labels]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    x = np.arange(len(bins)); w = 0.38
    ax[0].bar(x - w / 2, bins.rmse, w, label="RMSE", color=COL["hybrid"]); ax[0].bar(x + w / 2, bins.bias, w, label="bias", color=COL["app"])
    for i, n in enumerate(bins.n):
        ax[0].text(i, max(bins.rmse[i], bins.bias[i], 0) + 0.1, f"n={n}", ha="center", fontsize=7)
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels); ax[0].set_xlabel("reference height bin, m"); ax[0].set_ylabel("m"); ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_title("Error by height class (own five-site test)"); ax[0].legend()
    x = np.arange(len(sites))
    ax[1].bar(x - w / 2, sites.rmse, w, label="RMSE", color=COL["hybrid"]); ax[1].bar(x + w / 2, sites.bias, w, label="bias", color=COL["app"])
    for i, n in enumerate(sites.n):
        ax[1].text(i, max(sites.rmse[i], sites.bias[i], 0) + 0.1, f"n={n}", ha="center", fontsize=7)
    ax[1].set_xticks(x); ax[1].set_xticklabels(sites.site); ax[1].set_ylabel("m"); ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_title("Error by site"); ax[1].legend()
    footnote(fig, f"runs/{run}/eval/test_metrics.json (15 953 test instances, per instance); journal 205, 210")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); f = out / "fig13_error_by_bin_and_site.png"; fig.savefig(f, dpi=300); plt.close(fig)
    return f


def fig17_method_comparison(runs: Path, out: Path) -> Path:
    base = load(runs / "baselines_multi5/baselines.json")
    own = [("hybrid, final recipe\n(mean of seeds 0/1)", np.mean([overall(runs / f"hybrid_multi5_final_s{s}/eval/test_metrics.json")["rmse"] for s in (0, 1)]), COL["hybrid"]),
           ("hybrid v1", overall(runs / "hybrid_multi5_v1/eval/test_metrics.json")["rmse"], COL["hybrid"]),
           ("appearance only\n(single frame)", overall(runs / "single_image_multi5/eval/test_metrics.json")["rmse"], COL["app"]),
           ("stereo only", overall(runs / "multi5_baseline_v1/eval/test_metrics.json")["rmse"], COL["stereo"]),
           ("allometry\nper site", base["per_instance"]["allometry_site"]["rmse"], COL["base"]),
           ("site constant\n(train mean)", base["per_instance"]["const_site"]["rmse"], COL["base"]),
           ("train mean", base["per_instance"]["const_train"]["rmse"], COL["base"])]
    niwo = [("hybrid, final\n(seed 0)", pooled([overall(runs / f"hybrid_multi5_final_s0/eval_niwo/{s}_metrics.json") for s in ("train", "val", "test")]), COL["hybrid"]),
            ("hybrid v1", pooled([overall(runs / f"hybrid_multi5_v1/eval_niwo/{s}_metrics.json") for s in ("train", "val", "test")]), COL["hybrid"]),
            ("appearance only", pooled([overall(runs / f"single_image_multi5/eval_niwo/{s}_metrics.json") for s in ("train", "val", "test")]), COL["app"]),
            ("stereo only", pooled([overall(runs / f"multi5_baseline_v1/eval_niwo/{s}_metrics.json") for s in ("train", "val", "test")]), COL["stereo"])]
    niwo = [(l, m["rmse"], c) for l, m, c in niwo if m]
    old = [("hybrid ctrl,\n8-pair mean", next(x["rmse"] for x in load(runs / "hybrid_multi5_ctrl/eval_multipair/test_multipair.json")["summary"] if x["site"] == "all" and x["K"] == 8 and x["agg"] == "mean"), COL["hybrid"]),
           ("hybrid ctrl,\nsingle pair", overall(runs / "hybrid_multi5_ctrl/eval_test_multi/test_metrics.json")["rmse"], COL["hybrid"]),
           ("appearance only", overall(runs / "single_image_multi5/eval_test_multi/test_metrics.json")["rmse"], COL["app"]),
           ("stereo only", overall(runs / "multi5_baseline_v1/eval_test_multi/test_metrics.json")["rmse"], COL["stereo"]),
           ("allometry\n(BONA / HARV)", (3.12 + 3.66) / 2, COL["base"])]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [7, 4, 5]})
    for a, data, title in ((ax[0], own, "Own five-site test (15 953 instances)"), (ax[1], niwo, "Unseen site NIWO (all 6 361 trees)"),
                           (ax[2], old, "Old two-site test, 3 885 trees (different test set)")):
        x = np.arange(len(data))
        bars = a.bar(x, [d[1] for d in data], color=[d[2] for d in data], hatch=("//" if a is ax[2] else None), edgecolor="k", lw=0.4)
        for b_, d in zip(bars, data):
            a.text(b_.get_x() + b_.get_width() / 2, d[1] + 0.05, f"{d[1]:.2f}", ha="center", fontsize=7.5)
        a.set_xticks(x); a.set_xticklabels([d[0] for d in data], fontsize=6.5); a.set_ylabel("RMSE, m"); a.set_title(title, fontsize=9); a.grid(axis="y", alpha=0.3)
    ax[2].text(0.02, 0.97, "SGBM classical stereo on HARV: 19–28 m (off scale)\nallometry: per-site fits, BONA 3.12 / HARV 3.66", transform=ax[2].transAxes, va="top", fontsize=7)
    footnote(fig, "runs/*/eval/test_metrics.json, eval_niwo/*_metrics.json (pooled), eval_test_multi, eval_multipair/test_multipair.json (K=8 mean), "
                  "runs/baselines_multi5/baselines.json; allometry on the old test: docs/results_harv.md (journal 36); SGBM: journal 8")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); f = out / "fig17_method_comparison.png"; fig.savefig(f, dpi=300); plt.close(fig)
    return f


def seed_stats(values: list[float | None]) -> tuple[float, float, int] | None:
    """Mean, SD (ddof 1; 0 for one value) and count of the available per-seed values."""
    v = [x for x in values if x is not None]
    if not v:
        return None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0), len(v)


def fig17_method_comparison_3seeds(runs: Path, out: Path, niwo_eval: str = "eval_niwo_b1_hframe",
                                   name: str = "fig17_method_comparison_v2.png") -> Path:
    """Figure 7.2 redrawn with the three seeds of the final recipe (brief 25.09, B.8): every final-recipe bar is the mean of
    seeds 0-2 with +-1 SD whiskers; NIWO pooled over train/val/test at the per-frame flight height (journal 387, B.1);
    the multi-pair panel uses the final recipe (eval_multipair_b2, eval_test_multi) instead of the control model."""
    seeds = (0, 1, 2)
    fin = [f"hybrid_multi5_final_s{s}" for s in seeds]
    base = load(runs / "baselines_multi5/baselines.json")

    def rm(p: Path):
        m = overall(p)
        return m["rmse"] if m else None

    def niwo(run: str):
        m = pooled([overall(runs / run / niwo_eval / f"{s}_metrics.json") for s in ("train", "val", "test")])
        return m["rmse"] if m else None

    def k8(run: str):
        j = load(runs / run / "eval_multipair_b2/test_multipair.json")
        return next((x["rmse"] for x in j["summary"] if x["site"] == "all" and x["K"] == 8 and x["agg"] == "mean"), None) if j else None

    own = [("hybrid, final recipe\n(seeds 0-2)", seed_stats([rm(runs / r / "eval/test_metrics.json") for r in fin]), COL["hybrid"]),
           ("hybrid v1", seed_stats([rm(runs / "hybrid_multi5_v1/eval/test_metrics.json")]), COL["hybrid"]),
           ("appearance only\n(single frame)", seed_stats([rm(runs / "single_image_multi5/eval/test_metrics.json")]), COL["app"]),
           ("stereo only", seed_stats([rm(runs / "multi5_baseline_v1/eval/test_metrics.json")]), COL["stereo"]),
           ("allometry\nper site", seed_stats([base["per_instance"]["allometry_site"]["rmse"]]), COL["base"]),
           ("site constant\n(train mean)", seed_stats([base["per_instance"]["const_site"]["rmse"]]), COL["base"]),
           ("train mean", seed_stats([base["per_instance"]["const_train"]["rmse"]]), COL["base"])]
    nw = [("hybrid, final recipe\n(seeds 0-2)", seed_stats([niwo(r) for r in fin]), COL["hybrid"]),
          ("hybrid v1", seed_stats([niwo("hybrid_multi5_v1")]), COL["hybrid"]),
          ("appearance only", seed_stats([niwo("single_image_multi5")]), COL["app"]),
          ("stereo only", seed_stats([niwo("multi5_baseline_v1")]), COL["stereo"])]
    old = [("hybrid, final\n8-pair mean\n(seeds 0-2)", seed_stats([k8(r) for r in fin]), COL["hybrid"]),
           ("hybrid, final\nsingle pair\n(seeds 0-2)", seed_stats([rm(runs / r / "eval_test_multi/test_metrics.json") for r in fin]), COL["hybrid"]),
           ("appearance only", seed_stats([rm(runs / "single_image_multi5/eval_test_multi/test_metrics.json")]), COL["app"]),
           ("stereo only", seed_stats([rm(runs / "multi5_baseline_v1/eval_test_multi/test_metrics.json")]), COL["stereo"]),
           ("allometry\n(BONA / HARV)", seed_stats([(3.12 + 3.66) / 2]), COL["base"])]
    panels = [(own, "Own five-site test (15 953 instances)"), ([d for d in nw if d[1]], "Unseen site NIWO, all trees (per-frame flight height)"),
              (old, "HARV-BONA multi-pair test, 3 885 trees (different test set)")]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [7, 4, 5]})
    for a, (data, title) in zip(ax, panels):
        data = [d for d in data if d[1]]
        x = np.arange(len(data))
        means = [d[1][0] for d in data]
        sds = [d[1][1] if d[1][2] > 1 else 0.0 for d in data]
        bars = a.bar(x, means, color=[d[2] for d in data], hatch=("//" if a is ax[2] else None), edgecolor="k", lw=0.4)
        for i, d in enumerate(data):
            if d[1][2] > 1:
                a.errorbar(x[i], means[i], yerr=sds[i], fmt="none", ecolor="k", capsize=3, lw=0.8)
        for b_, d in zip(bars, data):
            mean, sd, n = d[1]
            a.text(b_.get_x() + b_.get_width() / 2, mean + sd + 0.05, f"{mean:.2f}" + (f"\n±{sd:.2f}" if n > 1 else ""), ha="center", fontsize=7)
        a.set_xticks(x); a.set_xticklabels([d[0] for d in data], fontsize=6.5); a.set_ylabel("RMSE, m"); a.set_title(title, fontsize=9); a.grid(axis="y", alpha=0.3)
    ax[2].text(0.02, 0.97, "SGBM classical stereo on HARV: 19–28 m (off scale)\nallometry: per-site fits, BONA 3.12 / HARV 3.66", transform=ax[2].transAxes, va="top", fontsize=7)
    footnote(fig, f"runs/*/eval/test_metrics.json, {niwo_eval}/*_metrics.json (pooled), eval_test_multi, eval_multipair_b2/test_multipair.json (K=8 mean), "
                  "runs/baselines_multi5/baselines.json; bars of the final recipe: mean of seeds 0-2, whiskers +-1 SD; brief 25.09 B.8")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); f = out / name; fig.savefig(f, dpi=300); plt.close(fig)
    return f


def fig21_second_frame_ablation(runs: Path, out: Path, run: str = "hybrid_multi5_final_s0") -> Path:
    p = runs / run / "eval_analysis/second_frame_ablation_neon_multi5_bl_test.csv"
    d = pd.read_csv(p)
    order = [("real", "real frame B"), ("b_is_a", "B := A\n(zero parallax)"), ("b_shuffled", "another tree's B"), ("b_blur_a", "blurred A as B")]
    rows = []
    for key, label in order:
        g = d[d.variant == key]
        rows.append({"label": label, "hybrid": rmse(g.h - g.height_m), "stereo": rmse(g.h_st - g.height_m), "app": rmse(g.h_app - g.height_m), "alpha": g.alpha.mean()})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(t)); w = 0.27
    for i, (col, lab, c) in enumerate((("stereo", "stereo branch h_st", COL["stereo"]), ("app", "appearance branch h_app", COL["app"]), ("hybrid", "hybrid h", COL["hybrid"]))):
        b = ax.bar(x + (i - 1) * w, t[col], w, label=lab, color=c)
        for bb, v in zip(b, t[col]):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(t.label, fontsize=8); ax.set_ylabel("RMSE on the five-site test, m"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"What the second frame contributes (same checkpoint, no retraining); gate α = {t.alpha.iloc[0]:.2f} in every variant")
    fig.tight_layout(); f = out / "fig21_second_frame_ablation.png"; fig.savefig(f, dpi=300, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    return f


def fig19_gate(runs: Path, out: Path, run: str = "hybrid_multi5_final_s0") -> Path:
    d = pd.read_csv(runs / run / "eval_analysis/second_frame_ablation_neon_multi5_bl_test.csv")
    d = d[d.variant == "real"].copy()
    d["adv"] = (d.h_app - d.height_m).abs() - (d.h_st - d.height_m).abs()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for s, g in d.groupby("site"):
        ax[0].hist(g.alpha, bins=40, range=(0, 0.6), histtype="step", label=f"{s} (mean {g.alpha.mean():.2f})")
    ax[0].set_xlabel("gate weight α (share of the stereo branch)"); ax[0].set_ylabel("trees"); ax[0].legend(); ax[0].set_title("α is nearly constant on every site")
    ax[1].scatter(d.adv, d.alpha, s=2, alpha=0.15, color=COL["hybrid"])
    r = np.corrcoef(d.adv, d.alpha)[0, 1]
    ax[1].set_xlim(-8, 8); ax[1].set_xlabel("|appearance error| − |stereo error|, m  (> 0: stereo is closer)"); ax[1].set_ylabel("α")
    ax[1].set_title(f"α vs which branch is right: r = {r:+.2f}")
    fig.tight_layout(); f = out / "hybrid_gate_alpha_analysis.png"; fig.savefig(f, dpi=300, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    return f


def fig20_confidence(runs: Path, out: Path, run: str = "hybrid_multi5_a4",
                     name: str = "hybrid_confidence_rejection_curve.png") -> Path:
    c = pd.read_csv(runs / run / "eval_analysis/confidence_curve.csv"); k = pd.read_csv(runs / run / "eval_analysis/confidence_calibration.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for by, lab, col in (("sigma", "drop by predicted σ (model)", COL["hybrid"]), ("random", "drop at random", COL["random"]), ("oracle", "drop by |error| (oracle)", COL["oracle"])):
        g = c[c.by == by]
        ax[0].plot(g.drop_pct, g.rmse, marker="o", ms=3, label=lab, color=col)
    ax[0].set_xlabel("trees dropped, %"); ax[0].set_ylabel("RMSE of the remaining trees, m"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Rejection curve (own test)")
    ax[1].bar(k.sigma_decile, k.abs_err_mean, color=COL["hybrid"])
    for i, (n, sm) in enumerate(zip(k.n, k.sigma_mean)):
        ax[1].text(k.sigma_decile[i], k.abs_err_mean[i] + 0.03, f"σ̄={sm:.2f}\nn={n}", ha="center", fontsize=6.5)
    ax[1].set_ylim(0, float(k.abs_err_mean.max()) * 1.22)
    ax[1].set_xlabel("predicted-σ bin (52 % of trees tie at σ = 1.00, hence few bins)"); ax[1].set_ylabel("mean |error|, m"); ax[1].set_title("Calibration of σ")
    footnote(fig, f"runs/{run}/eval_analysis/confidence_curve.csv, confidence_calibration.csv (scripts/diagnostics/confidence_curve.py); journal 194, 196; audit 15.09 (tie order, journal 212)")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); f = out / name; fig.savefig(f, dpi=300); plt.close(fig)
    return f


def fig_harv_crowns(data: Path, out: Path) -> Path:
    """Redraw Figure 5.1 from the original rasters/boxes with an unclipped title.

    Keep the historical 300 m window and all 1610 score-filtered boxes wholly
    inside it. Read the 1.7 GB crown table in chunks; no model is loaded.
    """
    import rasterio
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle
    from rasterio.windows import from_bounds

    target = out / "harv_tile_crowns_chm_v2.png"
    if target.exists():
        raise FileExistsError(target)
    bounds = (734350, 4704350, 734650, 4704650)
    cols = ["left", "bottom", "right", "top", "score", "height", "geo_index"]
    selected = []
    for c in pd.read_csv(data / "crowns/HARV_2019.csv", usecols=cols, chunksize=200000):
        keep = ((c.geo_index == "734000_4704000") & (c.score >= 0.5)
                & (c.left >= bounds[0]) & (c.bottom >= bounds[1])
                & (c.right <= bounds[2]) & (c.top <= bounds[3]))
        selected.append(c.loc[keep])
    crowns = pd.concat(selected, ignore_index=True)
    if len(crowns) != 1610 or not np.isfinite(crowns.height).all():
        raise ValueError("Figure 5.1 no longer matches its 1610 finite historical crown labels")
    rgb_path = data / "frames/DP3.30010.001/HARV/2019-08/2019_HARV_6_734000_4704000_image.tif"
    chm_path = data / "frames/DP3.30015.001/HARV/2019-08/NEON_D01_HARV_DP3_734000_4704000_CHM.tif"
    with rasterio.open(rgb_path) as r, rasterio.open(chm_path) as h:
        if r.crs.to_epsg() != 32618 or h.crs != r.crs:
            raise ValueError("Expected matched EPSG:32618 rasters")
        rgb = r.read([1, 2, 3], window=from_bounds(*bounds, transform=r.transform)).transpose(1, 2, 0)
        chm = h.read(1, window=from_bounds(*bounds, transform=h.transform), masked=True)
    extent = (bounds[0], bounds[2], bounds[1], bounds[3])
    norm = Normalize(0, float(chm.max()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    axes[0].imshow(rgb, extent=extent)
    boxes = [Rectangle((c.left, c.bottom), c.right-c.left, c.top-c.bottom) for c in crowns.itertuples()]
    axes[0].add_collection(PatchCollection(boxes, facecolor="none", edgecolor=plt.colormaps['viridis'](norm(crowns.height)), linewidth=0.35))
    axes[0].set_title("HARV 2019 · tile 734000_4704000\n1610 crown boxes (colour = lidar height)", fontsize=9)
    image = axes[1].imshow(chm, extent=extent, cmap="viridis", norm=norm)
    axes[1].set_title("NEON canopy height model\nDP3.30015.001 · 1 m", fontsize=9)
    fig.colorbar(image, ax=axes[1], label="m", shrink=0.82)
    for ax in axes:
        ax.set(xlim=extent[:2], ylim=extent[2:], xlabel="easting [m]", ylabel="northing [m]")
        ax.tick_params(labelsize=7)
    fig.savefig(target, dpi=300)
    plt.close(fig)
    return target


def fig_uav_pilot(frames: Path, out: Path, names: tuple[str, ...] = ("IMG_1111.JPG", "IMG_1113.JPG", "IMG_1107.JPG"),
                  name: str = "fig_uav_pilot_s2s.png") -> Path:
    """Figure 7.5 (journal 440): pilot frames of the S2S drone (28.09.2026, resized to 1280 x 720) side by side, labelled
    (a), (b), ...; written to a NEW file only."""
    f = out / name
    if f.exists():
        raise FileExistsError(f"{f} exists (nothing is overwritten)")
    fig, axes = plt.subplots(1, len(names), figsize=(6.3, 6.3 / len(names) * 9 / 16 + 0.45))
    for k, (ax, n) in enumerate(zip(np.atleast_1d(axes), names)):
        ax.imshow(plt.imread(frames / n))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(f"({chr(ord('a') + k)}) {Path(n).stem}", fontsize=8)
    footnote(fig, f"{frames.as_posix()} (pilot flight of 28.09.2026, journals 438-440)")
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f, dpi=300); plt.close(fig)
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--b8", action="store_true", help="only the three-seed redraws of Figures 6.2 and 7.2 into NEW files (_v2)")
    ap.add_argument("--uav-pilot", default=None, help="only Figure 7.5 from the pilot frames in this folder, into a NEW file")
    ap.add_argument("--learning-curves", action="store_true", help="only the training/validation curves of the final runs (journal 668)")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.learning_curves:
        print("wrote", fig_learning_curves(runs, out))
        return
    if a.uav_pilot:
        print("wrote", fig_uav_pilot(Path(a.uav_pilot), out))
        return
    if a.b8:
        for f in (out / "fig11_training_curves_v2.png", out / "fig17_method_comparison_v2.png"):
            if f.exists():
                raise SystemExit(f"{f} exists (nothing is overwritten)")
        print("wrote", fig11_training_curves(runs, out, name="fig11_training_curves_v2.png"))
        print("wrote", fig17_method_comparison_3seeds(runs, out))
        return
    for fn in (fig11_training_curves, fig13_error_by_bin_and_site, fig17_method_comparison, fig21_second_frame_ablation, fig19_gate, fig20_confidence):
        try:
            print("wrote", fn(runs, out))
        except Exception as e:  # noqa: BLE001 - report and continue with the other figures
            print("FAILED", fn.__name__, repr(e))


if __name__ == "__main__":
    main()
