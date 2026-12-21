"""PyTorch dataset over the instance files listed in ``index.csv``."""
from __future__ import annotations

import math

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .instances import Instance, load_instance
from .texture import coarsen

INDEX_COLUMNS = [
    "instance",
    "split",
    "plot_id",
    "site",
    "year",
    "height_m",
    "altitude_m",
    "score",
    "baseline_m",
    "gsd_m",
    "tree_id",      # <tile>/<crown number>: groups the pairs of one crown (pairs_per_tree > 1)
    "pair_rank",    # 0 = the target-baseline pair, 1.. = extra baselines
]

TENSOR_KEYS = ("patch_a", "patch_b", "height_m", "bbox_px", "altitude_m", "baseline_m", "gsd_m")
OPTIONAL_KEYS = ("crown_mask", "height_map", "synthetic_shift_px")


def _color_jitter(x: Tensor, rng: np.random.Generator) -> Tensor:
    gain = float(rng.uniform(0.8, 1.2))
    bias = float(rng.uniform(-0.08, 0.08))
    gamma = float(rng.uniform(0.8, 1.25))
    x = torch.clamp(x, 0, 1) ** gamma
    return torch.clamp(x * gain + bias, 0, 1)


def _stretch_x(a: Tensor, b: Tensor, bbox: Tensor, hmap: Tensor | None, s_x: float):
    """Resample both patches (and the height map) along x by factor s_x about the patch centre, keeping the patch size:
    content is stretched (s_x > 1) or squeezed (s_x < 1) and the bbox x-coordinates move accordingly."""
    size = a.shape[-1]
    c = (size - 1) / 2.0
    xs = torch.arange(size, dtype=torch.float32)
    src = c + (xs - c) / s_x  # source column for every output column
    grid_x = (src / (size - 1)) * 2 - 1
    grid_y = (torch.arange(size, dtype=torch.float32) / (size - 1)) * 2 - 1
    gy, gx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # (1,S,S,2) as (x,y)

    def warp(img: Tensor, mode: str = "bilinear") -> Tensor:
        return torch.nn.functional.grid_sample(img.unsqueeze(0), grid, mode=mode, padding_mode="border", align_corners=True)[0]

    a2, b2 = warp(a), warp(b)
    x0, y0, x1, y1 = bbox.tolist()
    nb = bbox.clone()
    nb[0] = float(min(max(c + (x0 - c) * s_x, 0.0), size - 1))
    nb[2] = float(min(max(c + (x1 - c) * s_x, 0.0), size - 1))
    h2 = None if hmap is None else warp(hmap.unsqueeze(0), "nearest")[0]
    return a2, b2, nb, h2


def rotate_patch(img: Tensor, angle_deg: float) -> Tensor:
    """(C,S,S) patch rotated by ``angle_deg`` about its centre (bilinear, reflection padding; align_corners=True so that
    multiples of 90 deg are exact).  Used for the appearance-branch rotation augmentation (journal 249).
    A full turn returns an exact copy: grid_sample at the identity grid was off by ~1.5e-6 (journal 324, 366)."""
    if float(angle_deg) % 360.0 == 0.0:
        return img.float().clone()
    t = math.radians(angle_deg)
    c, s_ = math.cos(t), math.sin(t)
    theta = torch.tensor([[c, -s_, 0.0], [s_, c, 0.0]], dtype=torch.float32).unsqueeze(0)
    grid = torch.nn.functional.affine_grid(theta, (1, img.shape[0], img.shape[1], img.shape[2]), align_corners=True)
    return torch.nn.functional.grid_sample(img.unsqueeze(0).float(), grid, mode="bilinear", padding_mode="reflection", align_corners=True)[0]


def instance_to_sample(inst: Instance, augment: bool = False, rng: np.random.Generator | None = None, stretch_prob: float = 0.0, stretch_max: float = 0.25,
                       app_rot_prob: float = 0.0) -> dict[str, Any]:
    a = inst.patch_a.float()
    b = inst.patch_b.float()
    bbox = torch.tensor(inst.bbox_px, dtype=torch.float32)
    crown = inst.crown_mask
    hmap = inst.height_map
    s = a.shape[-1]

    if augment:
        rng = rng or np.random.default_rng()
        a = _color_jitter(a, rng)
        b = _color_jitter(b, rng)
        if rng.uniform() < 0.5:  # vertical flip keeps the x-disparity sign
            a = torch.flip(a, dims=[1])
            b = torch.flip(b, dims=[1])
            y0, y1 = bbox[1].item(), bbox[3].item()
            bbox[1], bbox[3] = (s - 1) - y1, (s - 1) - y0
            crown = None if crown is None else torch.flip(crown, dims=[0])
            hmap = None if hmap is None else torch.flip(hmap, dims=[0])

    baseline = float(inst.baseline_m)
    offset = float(inst.disp_offset_px)
    if augment and stretch_prob > 0 and rng.uniform() < stretch_prob:
        # A6 (RAFT-Stereo Sec. 4, training details p. 5): stretch both patches along x by s; every disparity (and the pre-shift) scales by s,
        # which under d*gsd = B*h/(H-h) is exactly a baseline B' = s*B - the height label and the height map are unchanged.
        s_x = float(rng.uniform(1.0 - stretch_max, 1.0 + stretch_max))
        a, b, bbox, hmap = _stretch_x(a, b, bbox, hmap, s_x)
        baseline *= s_x
        offset *= s_x
    sample: dict[str, Any] = {
        "patch_a": a,
        "patch_b": b,
        "height_m": torch.tensor(float(inst.height_m), dtype=torch.float32),
        "bbox_px": bbox,
        "altitude_m": torch.tensor(float(inst.altitude_m), dtype=torch.float32),
        "baseline_m": torch.tensor(baseline, dtype=torch.float32),
        "gsd_m": torch.tensor(float(inst.gsd_m), dtype=torch.float32),
        "disp_offset_px": torch.tensor(offset, dtype=torch.float32),
        "plot_id": inst.plot_id,
        "site": inst.site,
        "orientation": inst.orientation,
    }
    if augment and app_rot_prob > 0 and rng.uniform() < app_rot_prob:
        # journal 249: the appearance branch gets patch A rotated by a random angle; the pair itself is untouched
        sample["patch_a_app"] = rotate_patch(a, float(rng.uniform(0.0, 360.0)))
    if crown is not None:
        sample["crown_mask"] = crown.bool().unsqueeze(0)
    if hmap is not None:
        sample["height_map"] = hmap.float().unsqueeze(0)
    return sample


def synthetic_shift(sample: dict[str, Any], inst: Instance, d_net: int, calib, rng: np.random.Generator | None = None) -> dict[str, Any]:
    """Parallax curriculum: replace patch B by patch A shifted by ``d_net`` pixels along +x (``x_B = x_A - d``), the
    vacated strip zeroed, and set the label / height map to the height that this disparity means for the instance
    geometry (``d_true = d_net + disp_offset_px``).  Such a pair can only be solved by reading the parallax, not by
    the crown's appearance, and it covers the whole disparity range (journal 37: the trained head saturated at
    ~25 px because appearance was the easier shortcut)."""
    a = sample["patch_a"]
    b = torch.roll(a, shifts=-int(d_net), dims=2).clone()
    w = b.shape[-1]
    if d_net > 0:
        b[:, :, w - int(d_net):] = 0.0
    elif d_net < 0:
        b[:, :, : -int(d_net)] = 0.0
    if rng is not None:
        b = _color_jitter(b, rng)
    d_true = float(d_net) + float(sample["disp_offset_px"])
    h = float(
        calib.disparity_to_height(
            torch.full((1, 1, 1, 1), d_true), altitude_m=sample["altitude_m"], baseline_m=sample["baseline_m"], gsd_m=sample["gsd_m"]
        ).flatten()[0]
    )
    out = dict(sample)
    out["patch_b"] = b
    out["height_m"] = torch.tensor(h, dtype=torch.float32)
    if "height_map" in out:
        out["height_map"] = torch.full_like(out["height_map"], h)
    out["synthetic_shift_px"] = torch.tensor(float(d_net), dtype=torch.float32)
    return out


class PairDataset(Dataset):
    """Reads ``index.csv`` and yields one sample per tree instance.

    ``shift_prob`` > 0 (training only) replaces that fraction of pairs by :func:`synthetic_shift` pairs with a
    network disparity drawn uniformly from ``[-0.8 * disp_offset_px, shift_max_px]``; needs ``calib``."""

    def __init__(
        self,
        root: str | Path,
        index_csv: str = "index.csv",
        split: str | None = "train",
        augment: bool = False,
        seed: int = 0,
        limit: int = 0,
        shift_prob: float = 0.0,
        shift_max_px: int = 120,
        calib=None,
        stretch_prob: float = 0.0,
        stretch_max: float = 0.25,
        app_rot_prob: float = 0.0,
        texture_prob: float = 0.0,
        texture_max: float = 3.0,
        texture_fixed: float = 1.0,
    ):
        self.stretch_prob = float(stretch_prob)
        self.texture_prob = float(texture_prob)
        self.texture_max = float(texture_max)
        self.texture_fixed = float(texture_fixed)
        self.stretch_max = float(stretch_max)
        self.app_rot_prob = float(app_rot_prob)
        if shift_prob > 0 and calib is None:
            raise ValueError("shift_prob > 0 needs a ScaleCalibration (calib=...)")
        self.shift_prob = float(shift_prob)
        self.shift_max_px = int(shift_max_px)
        self.calib = calib
        self.root = Path(root)
        index_path = self.root / index_csv
        if not index_path.exists():
            raise FileNotFoundError(f"dataset index not found: {index_path}")
        df = pd.read_csv(index_path)
        if split is not None:
            df = df[df["split"] == split]
        if limit:
            df = df.head(limit)
        self.index = df.reset_index(drop=True)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict[str, Any]:
        row = self.index.iloc[i]
        inst = load_instance(self.root / row["instance"])
        # journal 500: the texture of both patches coarsened by one factor (fixed for an evaluation, random in training);
        # no random number is drawn when the augmentation is off, so earlier runs keep their streams
        factor = self.texture_fixed
        if factor <= 1.0 and self.augment and self.texture_prob > 0 and self.rng.uniform() < self.texture_prob:
            factor = float(self.rng.uniform(1.0, self.texture_max))
        if factor > 1.0:
            inst.patch_a = coarsen(inst.patch_a, factor)
            inst.patch_b = coarsen(inst.patch_b, factor)
        sample = instance_to_sample(inst, augment=self.augment, rng=self.rng, stretch_prob=self.stretch_prob, stretch_max=self.stretch_max,
                                    app_rot_prob=self.app_rot_prob)
        if self.augment and self.shift_prob > 0 and self.rng.uniform() < self.shift_prob:
            lo = -int(0.8 * float(sample["disp_offset_px"]))
            d = int(self.rng.integers(lo, self.shift_max_px + 1))
            sample = synthetic_shift(sample, inst, d, self.calib, self.rng)
        sample["instance"] = str(row["instance"])
        if "tree_id" in row.index and pd.notna(row["tree_id"]):
            sample["tree_id"] = str(row["tree_id"])
        if "pair_rank" in row.index and pd.notna(row["pair_rank"]):
            sample["pair_rank"] = int(row["pair_rank"])
        return sample


def collate_pairs(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # optional tensors must be present for the whole batch or dropped
    keys = [k for k in batch[0] if k != "patch_a_app" and (k not in OPTIONAL_KEYS or all(k in b for b in batch))]
    for k in keys:
        vals = [b[k] for b in batch]
        if isinstance(vals[0], Tensor):
            out[k] = torch.stack(vals)
        else:
            out[k] = vals
    if any("patch_a_app" in b for b in batch):
        out["patch_a_app"] = torch.stack([b.get("patch_a_app", b["patch_a"]) for b in batch])
    return out


def _worker_init(worker_id: int) -> None:
    """Give every DataLoader worker its own augmentation stream (audit 14.09, journal 206): before this, the 8 workers
    forked one ``np.random.default_rng`` state and drew identical jitter / flip / stretch sequences (period = num_workers)."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset if info is not None else None
    if ds is not None and hasattr(ds, "rng"):
        ds.rng = np.random.default_rng([int(torch.initial_seed()) % (2**31), worker_id])


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int = 0, drop_last: bool = False) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_pairs,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=_worker_init if num_workers > 0 else None,
    )


def batch_to_device(batch: dict[str, Any], device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, Tensor) else v) for k, v in batch.items()}
