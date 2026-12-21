"""Typed configuration for the whole pipeline.

Defaults follow the model specification in thesis chapter 4.7 and the data
preparation plan in chapter 5.4.  Values can be overridden from a YAML file
and/or ``section.key=value`` strings on the command line.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: str = "data/dataset"             # folder with index.csv and instances/
    index_csv: str = "index.csv"
    patch_size: int = 256                  # 4.7.1: 256x256 RGB patches
    margin_px: int = 32                    # 4.7.1: ground context around the crown bbox
    edge_margin_px: int = 16               # 5.4.3: drop boxes closer than this to the tile edge
    min_score: float = 0.5                 # 5.4.5: NEON DeepForest confidence filter
    min_height_m: float = 3.0              # 5.4.5: label range filter
    max_height_m: float = 60.0
    max_bad_pixel_frac: float = 0.2        # 5.4.5: saturated / zero pixels
    split_fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)  # 5.4.2 plot-level split
    split_seed: int = 42
    pair_strategy: str = "cross_line"      # cross_line | along_track | any
    target_baseline_m: float = 300.0       # prefer the frame pair whose baseline is closest to this (0 = largest)
    pairs_per_tree: int = 1                # >1: several pairs per crown, baselines spread over baseline_range_m
    baseline_range_m: tuple[float, float] = (0.0, 0.0)  # [lo, hi] m for the extra pairs (pair 0 = target_baseline_m)
    align_baseline_to_x: bool = True       # transpose/flip the pair so the baseline is the +x axis
    rotate_to_baseline: bool = False       # audit 14.09 (journal 206/207): ROTATE the pair by the residual angle so the baseline is
                                           # exactly +x (transpose/flip leaves up to 45 deg; the unmatched y-shift of tall crowns
                                           # biased them low).  New datasets only - the stored instances of old builds are unrotated.
    rotate_random_angle: bool = False      # CONTROL for the rotated build (journal 231/232): with rotate_to_baseline, rotate the pair
                                           # by a random angle (deterministic per crown) instead of the baseline angle - same resampling,
                                           # no orientation normalisation.  Appearance-branch control only: the stored baseline vector is
                                           # then wrong for the stereo branch (extra["rot_random_deg"] records the angle).
    num_workers: int = 4
    augment: bool = True
    shift_aug_prob: float = 0.0            # p: replace patch B by patch A shifted by a random disparity (label from geometry)
    shift_aug_max_px: int = 120            # largest synthetic network disparity (d_true = d + disp_offset_px)
    stretch_aug_prob: float = 0.0          # A6: p of stretching both patches along x by s in [1-stretch_aug_max, 1+stretch_aug_max]
    stretch_aug_max: float = 0.25          #     (disparity scales by s -> baseline_m *= s, label unchanged; RAFT-Stereo Sec. 4, training details p. 5)
    texture_aug_prob: float = 0.0          # journal 500: p of coarsening both patches by a factor in [1, texture_aug_max]
    texture_aug_max: float = 3.0           #     (3 = a 0.30 m texture at 0.10 m; the Latvian orthophoto is 0.25 m, D-L1)
    texture_eval_factor: float = 1.0       #     fixed coarsening of both patches for an evaluation (1 = none)
    app_rot_aug_prob: float = 0.0          # journal 249: p of giving the APPEARANCE branch a copy of patch A rotated by a random angle (patch_a_app);
                                           # the stereo pair is untouched (parallax stays along x). Breaks the orientation cues of the rotated build (journal 246).


@dataclass
class ModelConfig:
    kind: str = "joint"                    # joint (thesis: flow + disparity) | single (appearance-only baseline)
    backbone: str = "resnet50"             # single-image baseline backbone: resnet18 | resnet50 | dinov2_small | dinov2_base
    variant: str = "large"                 # torchvision RAFT variant: large | small
    pretrained: str = "C_T_V2"             # FlyingChairs + FlyingThings3D weights ("" = random init)
    iters_flow: int = 12                   # GRU refinement iterations, flow head
    iters_disp: int = 12                   # GRU refinement iterations, disparity head
    corr_levels: int = 4
    corr_radius: int = 4
    freeze_encoder_epochs: int = 0         # optionally freeze the shared encoder for N epochs
    app_backbone: str = "resnet50"         # hybrid: appearance branch backbone
    app_pretrained: str = "1"              # hybrid: ImageNet weights for the appearance backbone ("" = random)
    app_freeze: bool = True                # hybrid: freeze the appearance backbone (only head + gate + stereo train)
    app_bn_fixed: bool = False             # hybrid control: retain appearance backbone BN running statistics (journal 323)
    gate_hidden: int = 64                  # hybrid: gate MLP width
    confidence: bool = False               # hybrid: A4 - MoL head (alpha, beta2) on the gate input -> per-tree sigma_m
    stereo_init: str = ""                  # hybrid: checkpoint whose weights initialise the stereo branch
    disp_init: str = "zero"                # hybrid: zero | appearance - start the disparity GRU from d0 = disparity(h_app) (A1)
    app_init: str = ""                     # hybrid: checkpoint whose weights initialise the appearance branch
    disp_context: str = "full"             # full | zero: what the disparity GRU sees of patch A (zero = correlation + current disparity only)
    disp_res: int = 8                      # 8 | 4: resolution of the disparity head. 4 = 1-D correlation + GRU on the 1/4-resolution encoder
                                           # features (RAFT-Stereo runs its correlation at 1/4; journal 249): f4 = up2(f8) + proj(layer2), proj zero-init
                                           # -> warm start from a 1/8 checkpoint; output upsampled x4 bilinearly (no convex mask at 1/4)


@dataclass
class GeometryConfig:
    # How pixel disparity is converted to metres (see treeheight.geometry.calib):
    #   ortho_dtm    - frames orthorectified onto a DTM (NEON L1 camera product):  h = d*gsd*H / (B + d*gsd)
    #   perspective  - raw perspective frames (thesis 4.7.4):                       Z = f*B/d, z = H - Z
    model: str = "ortho_dtm"
    altitude_m: float = 1000.0             # NEON AOP nominal flight altitude above ground
    gsd_m: float = 0.10                    # NEON camera ground sampling distance
    baseline_m: float = 370.0              # cross-track spacing between NEON flight lines (37 % overlap)
    focal_px: float | None = None          # perspective model only; default altitude/gsd
    # The patch-B window is pre-shifted along the baseline by the disparity of this height, so that
    # crowns of 0..2x this height stay inside the 256 px patch (d_true = d_net + disp_offset_px).
    offset_height_m: float = 12.0
    z1_region: str = "bbox"                # bbox | top_rows  (thesis: top 40 % rows; NEON label: whole bbox)
    top_fraction: float = 0.4              # used when z1_region == top_rows
    top_percentile: float = 99.0           # z1 = 99th percentile (matches the NEON CHM label)
    ring_px: int = 16                      # z0 ring width outside the bbox
    # z0 (local ground) estimator:  ring_median (thesis 4.7.4) | ring_percentile (low percentile of the ring,
    # for closed canopies where the ring is mostly neighbouring crowns) | zero (DTM-orthorectified frames:
    # the terrain is already the reference plane, h = z1; this is exactly how the NEON label is defined)
    z0_mode: str = "ring_median"
    ring_percentile: float = 10.0
    max_height_m: float = 80.0             # clamp for the height map


@dataclass
class LossConfig:
    berhu_c: float = 0.2                   # BerHu threshold c = 0.2 * max|err| per batch
    lambda_flow: float = 0.1               # L = L_height + lambda * L_flow
    ssim_alpha: float = 0.85               # photometric = alpha*(1-SSIM)/2 + (1-alpha)*L1
    sequence_gamma: float = 0.8            # RAFT-style weighting of intermediate iterations
    lambda_disp_photo: float = 0.0         # optional photometric self-supervision of the disparity head
    lambda_ground: float = 0.0             # optional |z0| penalty: anchors the absolute disparity (ground = 0 in ortho_dtm)
    lambda_dense: float = 0.0              # optional dense height supervision (synthetic data only)
    lambda_final: float = 1.0              # hybrid: BerHu on the gated height
    lambda_app: float = 0.5                # hybrid: BerHu on the appearance branch alone
    lambda_stereo: float = 1.0             # hybrid: weight of the stereo branch's JointLoss
    height_weight_bins: tuple[float, ...] = ()   # A3: bin edges in metres, e.g. (10, 20, 30); () = no re-weighting
    height_weights: tuple[float, ...] = ()       #     one weight per bin (len = len(bins)+1), e.g. (1, 1, 2, 4); Illarionova 2022 Eq. 11
    log_height_loss: bool = False                #     BerHu on log1p(h) instead of h (relative error; DA3 Sec. 3.4)
    height_loss: str = "berhu"                   # A4: berhu | mol - loss on the hybrid's fused height (mol needs model.confidence)
    mol_unit_m: float = 1.0                      #     MoL narrow-component scale in metres (SEA-RAFT: 1 px)
    mol_beta_max: float = 4.0                    #     MoL upper bound of beta2 = log(b2 / unit) (SEA-RAFT: 10)


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 8                    # 4.7.6
    accumulate_steps: int = 1              # gradient accumulation (6 GB GPU: batch 4 x 2)
    lr: float = 1e-4                       # 4.7.6 Adam, lr = 1e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    amp: bool = True                       # CUDA: fp16 + GradScaler; CPU: bf16 autocast (AMX), see training/amp.py
    amp_cpu: bool = True                   # allow the CPU bf16 path (False = fp32 on CPU)
    seed: int = 0
    out_dir: str = "runs/default"
    log_every: int = 20
    early_stop_patience: int = 10
    resume: str = ""                       # continue a run: weights + optimizer + schedule
    reset_schedule: bool = False           # with resume: fresh one-cycle over the remaining epochs (e.g. after a batch-size change)
    init_from: str = ""                    # fine-tune: load weights only (e.g. the HARV checkpoint), fresh optimizer
    cudnn_benchmark: bool = True           # autotune convolutions for the fixed 256 px input
    device: str = "auto"
    max_train_batches: int = 0             # >0 limits batches per epoch (smoke tests)
    max_val_batches: int = 0
    time_limit_min: float = 0.0            # >0: stop after the epoch in which this wall-clock budget is exceeded
    compile: bool = False                  # torch.compile the network for the step (CPU server: +33 %, journal 198); weights saved uncompiled


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_yaml(cls, path: str | Path | None = None, overrides: list[str] | None = None) -> "Config":
        cfg = cls()
        if path is not None:
            with open(path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            cfg = _merge_dataclass(cfg, raw)
        for ov in overrides or []:
            cfg.apply_override(ov)
        return cfg

    def apply_override(self, spec: str) -> None:
        """Apply ``section.key=value`` (value parsed as YAML)."""
        if "=" not in spec:
            raise ValueError(f"override must look like section.key=value, got {spec!r}")
        key, value = spec.split("=", 1)
        parts = key.strip().split(".")
        if len(parts) != 2:
            raise ValueError(f"override key must be section.key, got {key!r}")
        section = getattr(self, parts[0])
        if not hasattr(section, parts[1]):
            raise ValueError(f"unknown config key {key!r}")
        parsed = yaml.safe_load(value)
        current = getattr(section, parts[1])
        if isinstance(current, tuple) and isinstance(parsed, list):
            parsed = tuple(parsed)
        setattr(section, parts[1], _coerce_like(current, parsed, f"{parts[0]}.{parts[1]}"))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


def _merge_dataclass(obj: Any, raw: dict[str, Any]) -> Any:
    """Recursively copy keys of ``raw`` into dataclass ``obj`` (unknown keys raise)."""
    unknown = set(raw) - {f.name for f in fields(obj)}
    if unknown:
        raise ValueError(f"unknown config keys in {type(obj).__name__}: {sorted(unknown)}")
    for f in fields(obj):
        if f.name not in raw:
            continue
        value = raw[f.name]
        current = getattr(obj, f.name)
        if is_dataclass(current) and isinstance(value, dict):
            setattr(obj, f.name, _merge_dataclass(current, value))
        else:
            if isinstance(current, tuple) and isinstance(value, list):
                value = tuple(value)
            setattr(obj, f.name, _coerce_like(current, value, f"{type(obj).__name__}.{f.name}"))
    return obj


def _coerce_like(current: Any, value: Any, name: str) -> Any:
    """YAML 1.1 reads ``5e-5`` as a string (a float needs ``5.0e-5``) and ``--set`` values are strings too:
    convert to the type of the field's current value (int / float / bool); other types pass through."""
    if not isinstance(value, str):
        return value
    if isinstance(current, bool):
        if value.lower() in ("true", "1", "yes"):
            return True
        if value.lower() in ("false", "0", "no"):
            return False
        return value
    if isinstance(current, (int, float)):
        try:
            return int(value) if isinstance(current, int) else float(value)
        except ValueError as e:
            raise ValueError(f"{name}: cannot convert {value!r} to {type(current).__name__}") from e
    return value
