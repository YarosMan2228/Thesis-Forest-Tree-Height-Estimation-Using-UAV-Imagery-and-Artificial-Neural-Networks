"""Figures for the thesis: instance pairs, disparity / height maps, evaluation plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402


def _chw_to_hwc(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.clip(np.transpose(x, (1, 2, 0)), 0, 1)


def plot_instance(
    patch_a,
    patch_b,
    bbox_px,
    out_path: str | Path,
    height_map=None,
    disp=None,
    flow=None,
    title: str = "",
    ring_px: int = 16,
) -> Path:
    panels = 2 + (height_map is not None) + (disp is not None) + (flow is not None)
    fig, axes = plt.subplots(1, panels, figsize=(4 * panels, 4.2))
    axes = np.atleast_1d(axes)
    x0, y0, x1, y1 = [float(v) for v in bbox_px]
    for ax, img, name in ((axes[0], patch_a, "patch A"), (axes[1], patch_b, "patch B")):
        ax.imshow(_chw_to_hwc(img))
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="yellow", lw=1.5))
        ax.add_patch(Rectangle((x0 - ring_px, y0 - ring_px), x1 - x0 + 2 * ring_px, y1 - y0 + 2 * ring_px, fill=False, color="cyan", lw=1, ls="--"))
        ax.set_title(name)
        ax.axis("off")
    k = 2
    if height_map is not None:
        im = axes[k].imshow(np.asarray(height_map), cmap="viridis")
        axes[k].set_title("height map [m]")
        axes[k].axis("off")
        fig.colorbar(im, ax=axes[k], fraction=0.046)
        k += 1
    if disp is not None:
        im = axes[k].imshow(np.asarray(disp), cmap="magma")
        axes[k].set_title("disparity [px]")
        axes[k].axis("off")
        fig.colorbar(im, ax=axes[k], fraction=0.046)
        k += 1
    if flow is not None:
        f = np.asarray(flow)
        mag = np.hypot(f[0], f[1])
        im = axes[k].imshow(mag, cmap="cividis")
        axes[k].set_title("|flow| [px]")
        axes[k].axis("off")
        fig.colorbar(im, ax=axes[k], fraction=0.046)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_evaluation(preds: pd.DataFrame, out_dir: str | Path, prefix: str = "test") -> list[Path]:
    """Scatter (predicted vs reference) and residual histogram."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = preds["height_m"].to_numpy()
    p = preds["height_pred_m"].to_numpy()
    res = p - y
    paths = []

    fig, ax = plt.subplots(figsize=(5, 5))
    lim = [0, max(float(np.nanmax(y)), float(np.nanmax(p)), 1.0) * 1.05]
    ax.scatter(y, p, s=6, alpha=0.4)
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("reference height [m]")
    ax.set_ylabel("predicted height [m]")
    rmse = float(np.sqrt(np.mean(res**2)))
    ax.set_title(f"{prefix}: n={len(y)}, RMSE={rmse:.2f} m")
    fig.tight_layout()
    paths.append(out_dir / f"{prefix}_scatter.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(res, bins=40, color="tab:blue", alpha=0.8)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("residual (pred - ref) [m]")
    ax.set_ylabel("count")
    ax.set_title(f"{prefix}: bias={res.mean():+.2f} m")
    fig.tight_layout()
    paths.append(out_dir / f"{prefix}_residuals.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)
    return paths
