"""Schematic figures for the thesis: pipeline, network architecture, ortho-DTM parallax geometry."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402


def _box(ax, x, y, w, h, text, fc="#e8f1fa", ec="#2b5d8c", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def _arrow(ax, x0, y0, x1, y1, text="", fs=8, color="#333", dy=0.12):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, lw=1.3, color=color))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=fs, color=color,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))


def pipeline_figure(out: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    _box(ax, 0.2, 2.2, 2.2, 1.4, "Overlapping UAV / aerial\nRGB frames A and B\n(different flight lines)", fc="#f4f4f4", ec="#666")
    _box(ax, 3.0, 2.2, 2.6, 1.4, "Stage 1\nTree localisation\nDeepForest crown boxes\n(or NEON crown CSV)", fc="#fdf0e6", ec="#b5651d", bold=False)
    _box(ax, 6.2, 2.2, 2.9, 1.4, "Stage 2\nJoint flow + disparity network\nshared RAFT encoder,\n4-D flow head, 1-D disparity head", fc="#e8f1fa", ec="#2b5d8c")
    _box(ax, 9.7, 2.2, 3.1, 1.4, "Stage 3\nHeight inference\ndisparity -> metres,\nh = z1 - z0 per crown", fc="#e9f5e9", ec="#2e7d32")
    _arrow(ax, 2.4, 2.9, 3.0, 2.9)
    _arrow(ax, 5.6, 2.9, 6.2, 2.9, "patch\npairs", dy=0.75)
    _arrow(ax, 9.1, 2.9, 9.7, 2.9, "disparity\nmap", dy=0.75)
    _box(ax, 3.0, 0.3, 2.6, 1.1, "Training labels only:\nNEON lidar CHM height\n(99th percentile in the box)", fc="#f9e9e9", ec="#a33")
    _arrow(ax, 4.3, 1.4, 8.0, 2.2, "BerHu loss on h", color="#a33", dy=-0.35)
    _box(ax, 6.2, 0.3, 2.9, 1.1, "Self-supervision:\nphotometric SSIM + L1\n(A vs B warped by the flow)", fc="#f9e9e9", ec="#a33")
    _arrow(ax, 7.65, 1.4, 7.65, 2.2, color="#a33")
    _box(ax, 9.7, 0.3, 3.1, 1.1, "Output: height of every\ndetected tree [m]\n(no lidar heights at inference)", fc="#f4f4f4", ec="#666")
    _arrow(ax, 11.25, 2.2, 11.25, 1.4)
    ax.set_title("Proposed three-stage pipeline", fontsize=12)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def architecture_figure(out: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    _box(ax, 0.2, 4.4, 1.7, 1.2, "Patch A\n3 x 256 x 256", fc="#f4f4f4", ec="#666")
    _box(ax, 0.2, 2.2, 1.7, 1.2, "Patch B\n3 x 256 x 256", fc="#f4f4f4", ec="#666")
    _box(ax, 2.6, 3.0, 2.3, 1.9, "Shared feature encoder\n(RAFT residual CNN,\nFlyingChairs + FlyingThings3D)\n-> 256 ch @ 1/8 res", fc="#e8f1fa", ec="#2b5d8c")
    _box(ax, 2.6, 0.5, 2.3, 1.4, "Context encoder\n(patch A only)\n-> hidden state + context", fc="#e8f1fa", ec="#2b5d8c")
    _arrow(ax, 1.9, 5.0, 2.6, 4.4)
    _arrow(ax, 1.9, 2.8, 2.6, 3.4)
    _arrow(ax, 1.0, 4.4, 2.6, 1.2)
    # flow head
    _box(ax, 5.8, 4.4, 2.6, 1.4, "Flow head\n4-D all-pairs correlation\npyramid (4 levels, r = 4)", fc="#fdf0e6", ec="#b5651d")
    _box(ax, 8.9, 4.4, 2.0, 1.4, "GRU update block\n(6 iterations)", fc="#fdf0e6", ec="#b5651d")
    _box(ax, 11.2, 4.4, 1.6, 1.4, "Optical flow\n2 x 256 x 256", fc="#f4f4f4", ec="#666")
    # disparity head
    _box(ax, 5.8, 2.2, 2.6, 1.4, "Disparity head\n1-D correlation along +x,\nthe image axis closest to the\nbaseline (RAFT-Stereo)", fc="#e9f5e9", ec="#2e7d32")
    _box(ax, 8.9, 2.2, 2.0, 1.4, "GRU update block\n(8 iterations)", fc="#e9f5e9", ec="#2e7d32")
    _box(ax, 11.2, 2.2, 1.6, 1.4, "Disparity\n1 x 256 x 256", fc="#f4f4f4", ec="#666")
    _arrow(ax, 4.9, 4.3, 5.8, 5.1, "features A, B", dy=0.25)
    _arrow(ax, 4.9, 3.6, 5.8, 2.9, "features A, B", dy=-0.45)
    _arrow(ax, 4.9, 1.5, 9.9, 2.2, "context + hidden state", color="#2b5d8c", dy=-0.4)
    # Route context through the gap between heads and updates, clear of the head label.
    ax.plot([4.9, 8.65, 8.65, 9.9], [1.7, 1.7, 4.05, 4.05], color="#2b5d8c", lw=1.3)
    _arrow(ax, 9.9, 4.05, 9.9, 4.4, color="#2b5d8c")
    _arrow(ax, 8.4, 5.1, 8.9, 5.1)
    _arrow(ax, 10.9, 5.1, 11.2, 5.1)
    _arrow(ax, 8.4, 2.9, 8.9, 2.9)
    _arrow(ax, 10.9, 2.9, 11.2, 2.9)
    _box(ax, 8.9, 0.3, 3.9, 1.1, "Stage 3:  disparity + pre-shift -> height map (H, B, GSD)\nz1 = 99th pct in the crown box, z0 = ground, h = z1 - z0", fc="#f9e9e9", ec="#a33", fs=8.5)
    _arrow(ax, 12.0, 2.2, 12.0, 1.4)
    ax.set_title("Stereo branch: joint flow + disparity network, shared encoders, two correlation heads", fontsize=12)
    out = Path(out)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def parallax_figure(out: str | Path, H: float = 1000.0, B: float = 400.0, h: float = 25.0) -> Path:
    """Why a crown moves between two DTM-orthorectified frames: delta = r * h / (H - h)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    # side view (not to scale): terrain, tree, two cameras, rays to the crown top
    ax.plot([-600, 800], [0, 0], color="#7a5c3a", lw=3, label="terrain (DTM)")
    xt = 150.0
    ax.plot([xt, xt], [0, h * 8], color="#2e7d32", lw=4)  # exaggerated tree
    ax.plot(xt, h * 8, "o", color="#2e7d32", ms=9, label="crown top (height h)")
    cams = [(0.0, "camera A (nadir at 0)", "#2b5d8c"), (B, "camera B (nadir at B)", "#b5651d")]
    for cx, lab, col in cams:
        ax.plot(cx, 420, "v", color=col, ms=14, label=lab)
        # ray from camera through the crown top down to the DTM
        t = 420 / (420 - h * 8)
        xg = cx + (xt - cx) * t
        ax.plot([cx, xg], [420, 0], "--", color=col, lw=1.3)
        ax.plot(xg, 0, "x", color=col, ms=10)
        ax.annotate("", xy=(xg, -25), xytext=(xt, -25), arrowprops=dict(arrowstyle="<->", color=col))
    ax.text(xt + 60, -60, "displacement on the ortho grid  =  r · h / (H − h)", fontsize=9)
    ax.set_xlim(-300, 900)
    ax.set_ylim(-120, 470)
    ax.set_yticks([])
    ax.set_xlabel("ground coordinate [m]  (heights exaggerated)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Orthorectification onto the DTM keeps the parallax of objects above it")
    # right: disparity vs height for the NEON geometry
    ax = axes[1]
    hh = np.linspace(0, 40, 200)
    for b, col in ((250, "#2b5d8c"), (400, "#b5651d"), (550, "#2e7d32")):
        d = b * hh / ((H - hh) * 0.1)
        ax.plot(hh, d, color=col, lw=2, label=f"baseline B = {b} m")
    ax.axhline(256 / 2, color="k", ls=":", lw=1)
    ax.text(1, 132, "half patch width (128 px)", fontsize=8)
    ax.set_xlabel("crown height h [m]")
    ax.set_ylabel("disparity between frames [px]  (H = 1000 m, GSD = 0.1 m)")
    ax.set_title("d · GSD = B · h / (H − h)   ->   h = d · GSD · H / (B + d · GSD)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    out = Path(out)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def hybrid_figure(out: str | Path) -> Path:
    """The final two-branch model: stereo branch + appearance branch, fused by a gate (registry C14)."""
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(-0.45, 13)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    # Both patches sit beside the stereo branch, so their arrows are horizontal; patch A reaches the appearance
    # branch by a line around patch B, so that no arrow crosses a box or another arrow.
    _box(ax, 0.2, 3.95, 1.6, 0.85, "Patch A\n3 x 256 x 256", fc="#f4f4f4", ec="#666")
    _box(ax, 0.2, 2.9, 1.6, 0.85, "Patch B\n3 x 256 x 256\n(pre-shifted)", fc="#f4f4f4", ec="#666", fs=8.5)
    # stereo branch
    _box(ax, 2.5, 2.9, 3.0, 1.9, "Stereo branch (Fig. 4.2)\nshared RAFT encoders,\nflow head: 4-D correlation, 6 it.\ndisparity head: 1-D correlation, 8 it.",
         fc="#e8f1fa", ec="#2b5d8c", fs=8.5)
    _box(ax, 6.1, 2.9, 2.7, 1.9, "Geometry (Ch. 3)\ndisparity -> height map\nh = d·g·H / (|B| + d·g)\nh_st = P99 in the crown box", fc="#e9f5e9", ec="#2e7d32", fs=8.5)
    _arrow(ax, 1.8, 4.375, 2.5, 4.375)
    _arrow(ax, 1.8, 3.325, 2.5, 3.325)
    _arrow(ax, 5.5, 3.85, 6.1, 3.85, "disparity", dy=0.1)
    # appearance branch
    _box(ax, 2.5, 0.3, 3.0, 1.9, "Appearance branch\nResNet-50 (ImageNet -> NEON,\nfrozen in the hybrid)\n-> 8 x 8 feature tokens of patch A", fc="#fdf0e6", ec="#b5651d", fs=8.5)
    _box(ax, 6.1, 0.3, 2.7, 1.9, "Query head (as DINOvTree)\none learnable query,\ncross-attention, MLP\n-> h_app", fc="#fdf0e6", ec="#b5651d", fs=8.5)
    ax.add_patch(FancyArrowPatch(path=MplPath([(0.18, 4.375), (-0.2, 4.375), (-0.2, 1.25), (2.48, 1.25)]), arrowstyle="-|>",
                                 mutation_scale=14, lw=1.3, color="#333", joinstyle="miter"))
    ax.text(1.0, 1.35, "patch A only", ha="center", va="bottom", fontsize=8, color="#333")
    _arrow(ax, 5.5, 1.25, 6.1, 1.25, "tokens", dy=0.1)
    # gate and output
    _box(ax, 9.4, 2.0, 3.4, 1.9, "Gate MLP (64 hidden)\ninput: h_app, h_st, |h_app - h_st|,\nappearance features\n-> alpha in (0, 1)", fc="#f3e9f7", ec="#6a3d8a", fs=8.5)
    _arrow(ax, 8.8, 3.85, 9.4, 3.3, "h_st", dy=0.1)
    _arrow(ax, 8.8, 1.25, 9.4, 2.5, "h_app", dy=-0.35)
    _box(ax, 9.4, 4.25, 3.4, 1.0, "h = alpha · h_st + (1 - alpha) · h_app\n(after training alpha ≈ 0.22, nearly constant)", fc="#f9e9e9", ec="#a33", fs=8.5)
    _arrow(ax, 11.1, 3.9, 11.1, 4.25)
    _box(ax, 9.4, 0.3, 3.4, 1.2, "Training loss: BerHu(h) + 0.5 · BerHu(h_app)\n+ stereo terms (per-iteration BerHu,\n0.1 photometric, 0.5 dense CHM)", fc="#f4f4f4", ec="#666", fs=8)
    ax.set_title("Final two-branch model: parallax (stereo) and appearance, fused by a gate", fontsize=12)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def all_diagrams(fig_dir: str | Path) -> list[Path]:
    fig_dir = Path(fig_dir)
    return [pipeline_figure(fig_dir / "fig_pipeline.png"), architecture_figure(fig_dir / "fig_architecture.png"), parallax_figure(fig_dir / "fig_parallax_geometry.png"),
            hybrid_figure(fig_dir / "fig_hybrid_architecture.png")]
