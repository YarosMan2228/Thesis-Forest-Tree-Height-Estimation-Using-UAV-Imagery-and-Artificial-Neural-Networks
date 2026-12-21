"""Figures requested by the supervisor (5 Nov 2026): example image pairs of every dataset (Appendix 1) and a visual
explanation of the patch-B pre-shift and of pair rendering (Chapter 5).

Usage:  python scripts/make_dataset_figures.py   -> docs/figures/appx_pairs_*.png, fig_preshift.png, fig_rendering.png
Only reads stored instances (*.pt); nothing is recomputed.
"""
from __future__ import annotations

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})


def load(path):
    return torch.load(os.path.join(ROOT, path), weights_only=False)


def img(t):
    a = t.numpy() if hasattr(t, "numpy") else np.asarray(t)
    a = a.astype(np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    a = np.transpose(a, (1, 2, 0))
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def box(ax, bbox, color="yellow"):
    x0, y0, x1, y1 = bbox
    ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=1.2))


def pick(index_csv, prefix="", site=None, target_h=None, split="test", seed=0):
    d = pd.read_csv(os.path.join(ROOT, index_csv))
    if site is not None:
        d = d[d.site == site]
    if split and "split" in d and (d.split == split).any():
        d = d[d.split == split]
    if "pair_rank" in d:
        d = d[d.pair_rank == 0]
    if target_h is not None:
        d = d.iloc[(d.height_m - target_h).abs().argsort()[:20]]
    r = d.sample(1, random_state=seed).iloc[0] if len(d) > 1 else d.iloc[0]
    return os.path.join(prefix or os.path.dirname(index_csv), r.instance)


def pair_panel(ax_a, ax_b, x, title):
    ax_a.imshow(img(x["patch_a"]))
    ax_b.imshow(img(x["patch_b"]))
    box(ax_a, x["bbox_px"])
    box(ax_b, x["bbox_px"])
    for ax in (ax_a, ax_b):
        ax.set_xticks([]), ax.set_yticks([])
    ax_a.set_ylabel(title, fontsize=8)
    ax_a.set_title("A", fontsize=8, pad=2)
    ax_b.set_title("B (pre-shifted)", fontsize=8, pad=2)


def caption(x, name):
    s = f"{name}\nh = {x['height_m']:.1f} m"
    if x.get("baseline_m"):
        s += f", B = {x['baseline_m']:.0f} m"
    if x.get("altitude_m"):
        s += f", H = {x['altitude_m']:.0f} m"
    return s


def grid(items, fname, ncols_pairs=2):
    n = len(items)
    rows = int(np.ceil(n / ncols_pairs))
    fig, axs = plt.subplots(rows, 2 * ncols_pairs, figsize=(6.3, 1.75 * rows + 0.2))
    axs = np.atleast_2d(axs)
    for k in range(rows * ncols_pairs):
        r, c = divmod(k, ncols_pairs)
        aa, ab = axs[r, 2 * c], axs[r, 2 * c + 1]
        if k >= n:
            aa.axis("off"), ab.axis("off")
            continue
        path, name = items[k]
        x = load(path)
        pair_panel(aa, ab, x, caption(x, name))
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.6)
    fig.savefig(os.path.join(OUT, fname), dpi=200)
    plt.close(fig)
    print("wrote", fname)


def appendix_figures():
    neon = []
    for site in ["HARV", "BONA", "DEJU", "RMNP", "YELL"]:
        neon.append((pick("data/neon_multi5_bl/index_clean.csv", "data/neon_multi5_bl", site, 18), f"NEON {site}, real"))
        neon.append((pick("data/neon_multi5_render/index.csv", "data/neon_multi5_render", site, 18), f"NEON {site}, rendered"))
    grid(neon, "appx_pairs_neon5.png")
    other = [
        (pick("data/neon_niwo/index.csv", "data/neon_niwo", None, 15), "NEON NIWO, real (transfer)"),
        (pick("data/neon_niwo_render/index.csv", "data/neon_niwo_render", None, 15), "NEON NIWO, rendered"),
        (pick("data/neon_bart_hframe/index.csv", "data/neon_bart_hframe", None, 18), "NEON BART, real (test)"),
        (pick("data/neon_tall_render/SERC/index.csv", "data/neon_tall_render/SERC", None, 28), "NEON SERC, rendered"),
        (pick("data/neon_tall_render/TEAK/index.csv", "data/neon_tall_render/TEAK", None, 30), "NEON TEAK, rendered"),
        (pick("data/neon_tall_render/TALL/index.csv", "data/neon_tall_render/TALL", None, 28), "NEON TALL, rendered"),
    ]
    grid(other, "appx_pairs_neon_other.png")
    europe_uav_figure()


# Pairs of the own flights for Fig. A1.3: datasets built with the corrected camera heading (FlightYawDegree, journal 643).
# Until thesis v23 the examples were cut on 05.11 from the datasets of the old labels (runs/ft_own_riga_595,
# runs/final_drone_test_2026-10-19), where a label lay a median of 2-19 m from its tree (journals 643, 707).
# (dataset, height near which the example is taken, seed of the choice among the 20 nearest heights, name)
OWN_PAIRS = [
    ("runs/relabel_643/riga17/kipsala_50m/ds_gsd010", 12, 0, "Ķīpsala, DJI Neo 2"),
    ("runs/relabel_643/riga17/A_35m/ds_gsd010", 18, 1, "Kronvalda park, DJI Neo 2"),   # seed 0 gives a patch at the frame border
    ("runs/relabel_643/mezaparks/s47_50m/ds_gsd010", 22, 0, "Mežaparks, DJI Neo 2"),
    ("runs/relabel_643/uzvaras/s03_50m/ds_gsd010", 20, 0, "Uzvaras park (final test)"),
    ("runs/relabel_643/uzvaras/s14_50m/ds_gsd010", 12, 0, "Uzvaras park (final test)"),
]


def europe_uav_figure():
    ofo = max(glob.glob(os.path.join(ROOT, "data/ofo/*_test0929b/dataset/index.csv")), key=lambda f: len(pd.read_csv(f)))
    ofo_dir = os.path.relpath(os.path.dirname(ofo), ROOT)
    eu = [
        (pick("data/latvia_like/krk_render/index.csv", "data/latvia_like/krk_render", None, 10), "Krkonoše (CZ), rendered"),
        (pick("data/latvia_like/lgia_render/index.csv", "data/latvia_like/lgia_render", None, 20), "Latvia LĢIA, rendered"),
        (pick(os.path.relpath(ofo, ROOT), ofo_dir, None, 20), "OFO (USA), real UAV"),
    ]
    for ds, h, seed, name in OWN_PAIRS:
        eu.append((pick(f"{ds}/index.csv", ds, None, h, split=None, seed=seed), name))
        print("  ", name, "<-", eu[-1][0])
    grid(eu, "appx_pairs_europe_uav.png")


def preshift_figure():
    # tree with an almost pure-x baseline, rendered (true parallax)
    d = pd.read_csv(os.path.join(ROOT, "data/neon_multi5_render/index.csv"))
    d = d[(d.site == "HARV") & (d.pair_rank == 0) & d.height_m.between(24, 30)]
    x = None
    for inst in d.instance.head(400):
        y = load(os.path.join("data/neon_multi5_render", inst))
        bx, by = y["baseline_vec_m"]
        if abs(by) / y["baseline_m"] < 0.08 and 300 < y["baseline_m"] < 420:
            x = y
            break
    d0 = x["disp_offset_px"]
    dh = disparity(x["height_m"], x["baseline_m"], x["altitude_m"])
    a, b = img(x["patch_a"]), img(x["patch_b"])
    raw = unshift(b, x)

    fig = plt.figure(figsize=(6.3, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1])
    ax = fig.add_subplot(gs[0, :2])
    h = np.linspace(0, 40, 200)
    neon = disparity(h, 300, 1000)
    uav = disparity(h, 7.5, 50)
    ax.plot(h, neon, "C0", label="NEON-like pair: H = 1000 m, B = 300 m")
    ax.plot(h[h < 40], uav[h < 40], "C3", label="DJI Neo 2 pair: H = 50 m, B = 7.5 m (typical of own flights)")
    for curve, c in ((neon, "C0"), (uav, "C3")):
        d12 = np.interp(12, h, curve)
        ax.axhline(d12, color=c, ls=":", lw=0.9)
        ax.plot([12], [d12], "o", color=c, ms=4)
    ax.annotate("pre-shift d$_{offset}$ = disparity\nof a 12 m tree", xy=(12, disparity(12, 300, 1000)),
                xytext=(20, 150), arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8)
    lo, hi = disparity(3, 300, 1000) - disparity(12, 300, 1000), disparity(35, 300, 1000) - disparity(12, 300, 1000)
    ax.axhspan(disparity(3, 300, 1000), disparity(35, 300, 1000), color="C0", alpha=0.08)
    ax.text(0.5, disparity(35, 300, 1000) - 12, f"3–35 m trees (B = 300 m): residual d$_{{net}}$ from {lo:.0f} to +{hi:.0f} px", fontsize=8, color="C0")
    ax.set_xlabel("tree height h, m")
    ax.set_ylabel("disparity d = B·h / (gsd·(H − h)), px")
    ax.set_ylim(0, 260), ax.set_xlim(0, 40)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("(a) crown disparity grows with height; the network predicts only d − d$_{offset}$", fontsize=8.5)
    axt = fig.add_subplot(gs[0, 2])
    axt.axis("off")
    axt.text(0, 0.95,
             "Without the pre-shift a 30–35 m crown\nat 300–400 m baselines moves by\n"
             f"{disparity(30, 300, 1000):.0f}–{disparity(35, 400, 1000):.0f} px and partly leaves the\n"
             "256 px (25.6 m) window of B.\n\nShifting the B window by the disparity\n"
             "of a 12 m tree keeps the crown inside\nand centres the residual that the\n"
             "network has to estimate around zero.\n\nThe same rule (12 m) must be used\nfor drone pairs: a 3 m pre-shift\n"
             "produced residuals never seen in\ntraining and tall trees were\nunderestimated (Appendix 5).",
             va="top", fontsize=8)
    titles = ["(b) patch A", f"(c) B without pre-shift\n(crown shifted by {dh:.0f} px)",
              f"(d) B pre-shifted by {d0:.0f} px\n(residual {dh - d0:.0f} px)"]
    for k, (im, t) in enumerate(((a, titles[0]), (raw, titles[1]), (b, titles[2]))):
        axi = fig.add_subplot(gs[1, k])
        axi.imshow(im)
        box(axi, x["bbox_px"])
        if k:
            shifted_box(axi, x, dh if k == 1 else dh - d0)
        axi.set_xticks([]), axi.set_yticks([])
        axi.set_title(t, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_preshift.png"), dpi=200)
    plt.close(fig)
    print("wrote fig_preshift.png", x["height_m"], x["baseline_m"], d0, dh)


def rendering_figure():
    # same crown, same two frames (found by centroid; tree ids differ between the two builds)
    xr = load("data/neon_multi5_bl/instances/HARV_2019/725000_4708000/000043.pt")
    xs = load("data/neon_multi5_render/HARV/instances/HARV_2019/725000_4708000/000270.pt")
    assert xr["centroid_utm"] == xs["centroid_utm"] and xr["source_b"] == xs["source_b"]
    ds = disparity(xs["height_m"], xs["baseline_m"], xs["altitude_m"])

    fig = plt.figure(figsize=(6.3, 4.3))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0, :])
    xx = np.linspace(-40, 40, 400)
    chm = np.zeros_like(xx)
    for c, hh, w in ((-12, 22, 5), (6, 27, 6), (25, 14, 4)):
        chm = np.maximum(chm, hh * np.clip(1 - ((xx - c) / w) ** 2, 0, None) ** 0.6)
    ax.fill_between(xx, 0, chm, color="#4c9a2a", alpha=0.8, lw=0)
    ax.axhline(0, color="k", lw=0.8)
    H = 60  # compressed vertical scale for drawing only
    camA, camB = (-30, H), (30, H)
    ax.plot(*camA, "kv", ms=7), ax.plot(*camB, "kv", ms=7)
    ax.text(camA[0], H + 3, "camera A", ha="center", fontsize=8)
    ax.text(camB[0], H + 3, "camera B", ha="center", fontsize=8)
    ax.annotate("", xy=camB, xytext=camA, arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(0, H + 2.5, "baseline B", ha="center", fontsize=8)
    top = (6, 27)
    for cam, col in ((camA, "C0"), (camB, "C3")):
        t = (0 - cam[1]) / (top[1] - cam[1])
        gx = cam[0] + (top[0] - cam[0]) * t
        ax.plot([cam[0], gx], [cam[1], 0], color=col, lw=0.9, ls="--")
        ax.plot([cam[0], top[0]], [cam[1], top[1]], color=col, lw=1.6)
        ax.plot([gx], [0], "o", color=col, ms=4)
    ax.plot(*top, "ko", ms=4)
    ax.annotate("first hit of the ray with the\nlidar canopy surface (CHM);\ncolour taken from the camera's\nown NEON frame at this point",
                xy=top, xytext=(-41, 30), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(-38, -6, "output pixel q (ground point of a terrain-orthorectified view)", fontsize=8)
    ax.text(33, 14, "the crown top appears at different ground\npoints in A and B: d = B·h / (gsd·(H − h))", fontsize=8, ha="left")
    ax.set_xlim(-42, 62), ax.set_ylim(-9, H + 7)
    ax.axis("off")
    ax.set_title("(a) rendering a pair with true height parallax (one ray per output pixel and camera)", fontsize=8.5)
    for k, (x, t) in enumerate(((xr, "(b) real NEON A"), (xr, "(c) real NEON B"), (xs, "(d) rendered A"), (xs, f"(e) rendered B, d = {ds:.0f} px"))):
        axi = fig.add_subplot(gs[1, k])
        axi.imshow(img(x["patch_a"]) if k in (0, 2) else unshift(img(x["patch_b"]), x))
        box(axi, x["bbox_px"])
        if k == 3:
            shifted_box(axi, x, ds)
        axi.set_xticks([]), axi.set_yticks([])
        axi.set_title(t, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_rendering.png"), dpi=200)
    plt.close(fig)
    print("wrote fig_rendering.png", xs["height_m"], xs["baseline_m"], ds)


if __name__ == "__main__":
    import sys
    if "--only-europe-uav" in sys.argv:          # Fig. A1.3 alone (the NEON datasets are not needed)
        europe_uav_figure()
        sys.exit(0)
    if "--no-appendix" not in sys.argv:
        appendix_figures()
    preshift_figure()
    rendering_figure()
