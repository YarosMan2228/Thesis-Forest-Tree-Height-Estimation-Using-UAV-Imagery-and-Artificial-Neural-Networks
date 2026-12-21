"""Figures added in thesis v15 (journal 677).

    Fig. 1.1  fig_v15_methods.png      four ways to measure tree height (Chapter 1) - own schematic drawing
    Fig. 2.1  fig_v15_cues.png         three image cues read by neural networks (Chapter 2) - own schematic drawing
    Fig. 7.3  fig_v15_error_plot.png   error against reference height: NEON test and own flights (committee remark)

    .venv/Scripts/python scripts/thesis_edits/figures_v15.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs" / "figures"
GREEN, TRUNK, INK, BLUE, RED = "#4c9a52", "#7a5a3a", "#333333", "#2b5d8c", "#c0392b"


def tree(ax, x, h, w=None, ground=0.0, color=GREEN):
    w = w or 0.45 * h
    ax.add_patch(Rectangle((x - 0.03 * h, ground), 0.06 * h, 0.45 * h, fc=TRUNK, ec="none", zorder=2))
    ax.add_patch(Ellipse((x, ground + 0.68 * h), w, 0.64 * h, fc=color, ec="#2f6b35", lw=0.8, zorder=3))


def arrow(ax, p, q, color=INK, lw=1.0, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=lw, color=color, ls=ls, zorder=5,
                                 shrinkA=0, shrinkB=0))


def drone(ax, x, y, s=0.5):
    ax.add_patch(Rectangle((x - s / 2, y - s / 6), s, s / 3, fc=INK, ec="none", zorder=6))
    for dx in (-s / 2, s / 2):
        ax.plot([x + dx - s / 4, x + dx + s / 4], [y + s / 4, y + s / 4], color=INK, lw=1.4, zorder=6)
        ax.plot([x + dx, x + dx], [y, y + s / 4], color=INK, lw=1.0, zorder=6)


def panel(ax, title):
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.5, 8.2)
    ax.axis("off")
    ax.plot([0, 10], [0, 0], color="#6b4f2a", lw=1.6, zorder=1)
    ax.set_title(title, fontsize=9, loc="left", pad=2)


def methods_figure(out: Path) -> Path:
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.2), dpi=250)
    axs = axs.ravel()
    # (a) field instrument
    ax = axs[0]
    panel(ax, "(a) field instrument")
    tree(ax, 7.6, 6.2)
    eye = (1.4, 1.3)
    ax.plot([1.4, 1.4], [0, 1.3], color=INK, lw=2.2)
    ax.add_patch(Ellipse((1.4, 1.55), 0.45, 0.5, fc=INK, ec="none"))
    arrow(ax, eye, (7.6, 6.2), color=BLUE)
    arrow(ax, eye, (7.6, 0.0), color=BLUE)
    ax.plot([1.4, 7.6], [1.3, 1.3], color="#888", lw=0.8, ls=":")
    ax.annotate("", (7.6, -0.45), (1.4, -0.45), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    ax.text(4.5, -0.75, "distance D", ha="center", va="top", fontsize=8)
    ax.text(3.3, 2.75, "angle to the top", fontsize=7.5, color=BLUE, rotation=37, ha="center")
    ax.text(4.9, 0.72, "angle to the base", fontsize=7.5, color=BLUE, rotation=-11, ha="center")
    ax.annotate("", (9.2, 6.2), (9.2, 0), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.0))
    ax.text(9.45, 3.1, "h", color=RED, fontsize=10, va="center")
    # (b) UAV photogrammetry
    ax = axs[1]
    panel(ax, "(b) UAV photogrammetry")
    xs = [2.0, 4.0, 6.0, 8.0]
    for x, h in zip(xs, [3.6, 4.6, 3.0, 4.2]):
        tree(ax, x, h)
    for x in (2.2, 5.0, 7.8):
        drone(ax, x, 7.4)
        ax.add_patch(Polygon([(x, 7.2), (x - 2.6, 0), (x + 2.6, 0)], closed=True, fc=BLUE, ec="none", alpha=0.08))
        ax.plot([x, x - 2.6], [7.2, 0], color=BLUE, lw=0.5, alpha=0.6)
        ax.plot([x, x + 2.6], [7.2, 0], color=BLUE, lw=0.5, alpha=0.6)
    sx = np.linspace(0.6, 9.4, 200)
    sy = np.zeros_like(sx)
    for x, h in zip(xs, [3.6, 4.6, 3.0, 4.2]):
        sy = np.maximum(sy, h * np.clip(1 - ((sx - x) / (0.24 * h)) ** 2, 0, None) ** 0.5)
    ax.plot(sx, sy + 0.12, color=RED, lw=1.2, ls="--")
    ax.text(5.0, 5.55, "many overlapping photos", ha="center", fontsize=7.5, color=BLUE)
    ax.text(5.0, -0.75, "surface model − terrain model", ha="center", va="top", fontsize=8, color=RED)
    # (c) lidar
    ax = axs[2]
    panel(ax, "(c) laser scanning (lidar)")
    for x, h in zip(xs, [3.6, 4.6, 3.0, 4.2]):
        tree(ax, x, h)
    drone(ax, 5.0, 7.4, s=0.7)
    for x, y in [(1.0, 0.0), (2.0, 3.6), (3.0, 0.0), (4.0, 4.6), (5.0, 0.0), (6.0, 3.0), (7.0, 0.0), (8.0, 4.2), (9.0, 0.0)]:
        ax.plot([5.0, x], [7.2, y], color=RED, lw=0.7, ls="--", alpha=0.85)
        ax.plot([x], [y], marker="o", ms=3, color=RED, zorder=7)
    ax.text(5.0, -0.75, "returns from crowns and ground", ha="center", va="top", fontsize=8, color=RED)
    # (d) this thesis
    ax = axs[3]
    panel(ax, "(d) this thesis: two photos")
    tree(ax, 5.0, 4.6)
    drone(ax, 3.2, 6.7)
    drone(ax, 6.8, 6.7)
    for x in (3.2, 6.8):
        ax.plot([x, 5.0], [6.5, 4.6], color=BLUE, lw=0.9)
        ax.plot([x, 5.0 + (5.0 - x) * 4.6 / 1.9], [6.5, 0.0], color=BLUE, lw=0.9, ls=":")
    ax.annotate("", (6.8, 7.25), (3.2, 7.25), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    ax.text(5.0, 7.32, "baseline B", ha="center", va="bottom", fontsize=7.5)
    x1, x2 = 5.0 - 1.8 * 4.6 / 1.9, 5.0 + 1.8 * 4.6 / 1.9
    ax.annotate("", (x2, -0.4), (x1, -0.4), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.0))
    ax.text(5.0, -0.75, "shift of the crown top (parallax)", ha="center", va="top", fontsize=8, color=RED)
    ax.annotate("", (0.45, 6.7), (0.45, 0), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    ax.text(0.65, 3.4, "H", fontsize=9, va="center")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.06, hspace=0.12)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def crown_patch(ax, x0, y0, s, cx, label, shade="#dfe9d6"):
    ax.add_patch(Rectangle((x0, y0), s, s, fc=shade, ec=INK, lw=0.9))
    ax.add_patch(Ellipse((x0 + cx * s, y0 + 0.5 * s), 0.42 * s, 0.42 * s, fc=GREEN, ec="#2f6b35", lw=0.8))
    ax.plot([x0 + cx * s], [y0 + 0.5 * s], marker="+", ms=7, color="white", mew=1.4)
    ax.text(x0 + s / 2, y0 + s + 0.12, label, ha="center", va="bottom", fontsize=8)


def cues_figure(out: Path) -> Path:
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 2.5), dpi=250)
    for ax in axs:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
    ax = axs[0]
    ax.set_title("(a) single image: appearance", fontsize=9, loc="left", pad=2)
    crown_patch(ax, 0.2, 1.7, 2.6, 0.5, "one image")
    ax.add_patch(Rectangle((3.6, 2.3), 2.0, 1.4, fc="#e8f1fa", ec=BLUE, lw=1.0))
    ax.text(4.6, 3.0, "network", ha="center", va="center", fontsize=7.5)
    arrow(ax, (2.9, 3.0), (3.55, 3.0))
    arrow(ax, (5.65, 3.0), (6.25, 3.0))
    ax.text(6.35, 3.0, "depth or\nheight, scale\nnot fixed", va="center", fontsize=7.5)
    ax.text(5.0, 0.55, "learns how objects of a given size look", ha="center", fontsize=7.5, color=BLUE)
    ax = axs[1]
    ax.set_title("(b) stereo pair: disparity", fontsize=9, loc="left", pad=2)
    crown_patch(ax, 0.8, 1.6, 2.8, 0.68, "image A")
    crown_patch(ax, 5.4, 1.6, 2.8, 0.32, "image B")
    xa, xb = 5.4 + 0.68 * 2.8, 5.4 + 0.32 * 2.8
    ax.add_patch(Ellipse((xa, 3.0), 0.42 * 2.8, 0.42 * 2.8, fc="none", ec=RED, lw=0.9, ls="--"))
    ax.plot([xa, xa], [1.75, 4.25], color=RED, lw=0.8, ls=":")
    ax.plot([xb, xb], [1.75, 4.25], color=RED, lw=0.8, ls=":")
    ax.annotate("", (xb, 1.38), (xa, 1.38), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.1))
    ax.text((xb + xa) / 2, 1.22, "disparity d", ha="center", va="top", fontsize=8, color=RED)
    ax.text(5.0, 0.1, "the same point is found in both\nimages; d grows with height", ha="center", fontsize=7.5, color=BLUE)
    _ = xa
    ax = axs[2]
    ax.set_title("(c) two frames: optical flow", fontsize=9, loc="left", pad=2)
    ax.add_patch(Rectangle((2.6, 1.3), 4.8, 3.6, fc="#dfe9d6", ec=INK, lw=0.9))
    ax.add_patch(Ellipse((5.0, 3.1), 1.9, 1.9, fc=GREEN, ec="#2f6b35", lw=0.8, alpha=0.9))
    rng = np.random.default_rng(3)
    for gx in np.linspace(3.0, 7.0, 7):
        for gy in np.linspace(1.7, 4.5, 5):
            inside = (gx - 5.0) ** 2 + (gy - 3.1) ** 2 < 0.95 ** 2
            dx, dy = (0.52, 0.05) if inside else (0.24, 0.02)
            dx += rng.normal(0, 0.015)
            arrow(ax, (gx - dx / 2, gy - dy / 2), (gx + dx / 2, gy + dy / 2), color=RED if inside else "#666", lw=0.8)
    ax.text(5.0, 5.05, "motion vector (u, v) at every pixel", ha="center", va="bottom", fontsize=8)
    ax.text(5.0, 0.45, "points above the ground move more", ha="center", fontsize=7.5, color=BLUE)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.05)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def binned(h, e, edges):
    mid, mean, sd = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (h >= lo) & (h < hi)
        if k.sum() >= 5:
            mid.append((lo + hi) / 2)
            mean.append(float(e[k].mean()))
            sd.append(float(e[k].std()))
    return np.array(mid), np.array(mean), np.array(sd)


def error_figure(out: Path) -> Path:
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.5), dpi=250)
    ax = axs[0]
    p = pd.read_csv(ROOT / "runs/hybrid_multi5_final_s0/eval/test_predictions.csv")
    h, e = p.height_m.to_numpy(), (p.height_pred_m - p.height_m).to_numpy()
    ax.scatter(h, e, s=1.5, color="#9bb7d4", alpha=0.25, linewidths=0, rasterized=True)
    mid, mean, sd = binned(h, e, np.arange(2.5, 37.6, 2.5))
    ax.fill_between(mid, mean - sd, mean + sd, color=BLUE, alpha=0.18, lw=0)
    ax.plot(mid, mean, color=BLUE, lw=1.8, marker="o", ms=3.5, label="mean error ± SD (2.5 m bins)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlim(2, 38)
    ax.set_ylim(-12, 12)
    ax.set_xlabel("reference height (lidar), m")
    ax.set_ylabel("estimate − reference, m")
    ax.set_title(f"(a) NEON test, final model, {len(p) // 1000} {len(p) % 1000:03d} pairs", fontsize=9, loc="left")
    ax.legend(fontsize=8, loc="lower left", frameon=False)
    ax.grid(alpha=0.25)
    ax = axs[1]
    U = pd.read_csv(ROOT / "runs/relabel_643/uzvaras_trees_new.csv")
    L = pd.read_csv(ROOT / "runs/relabel_643/lgia_trees_new.csv")
    edges = np.array([3, 7.5, 12.5, 17.5, 22.5, 27.5, 36])
    for t, col, c, name in ((U, "FT", "#d98c1f", f"Uzvaras park, fine-tuned ({len(U)})"),
                            (L, "FT4", "#7b4ea3", f"LĢIA sites, fine-tuned ({len(L)})")):
        hh, ee = t.h.to_numpy(), (t[col] - t.h).to_numpy()
        ax.scatter(hh, ee, s=7, color=c, alpha=0.35, linewidths=0)
        mid, mean, _ = binned(hh, ee, edges)
        ax.plot(mid, mean, color=c, lw=1.9, marker="o", ms=4, label=name)
        mid, mean, _ = binned(hh, (t.K2 - t.h).to_numpy(), edges)
        ax.plot(mid, mean, color=c, lw=1.3, ls="--", marker="s", ms=3, alpha=0.9)
    ax.plot([], [], color="#555", lw=1.3, ls="--", marker="s", ms=3, label="the same trees, frozen K2")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlim(2, 36)
    ax.set_ylim(-26, 20)
    ax.set_xlabel("reference height (lidar), m")
    ax.set_title("(b) own flights; lines: mean error in 5 m bins", fontsize=9, loc="left")
    ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    for f, name in ((methods_figure, "fig_v15_methods.png"), (cues_figure, "fig_v15_cues.png"), (error_figure, "fig_v15_error_plot.png")):
        print(f(FIG / name))
