"""Metric scale calibration: pixel disparity -> metres (thesis 3.3, 4.7.4).

Two imaging models are supported.

``perspective`` (thesis 4.7.4, raw stereo frames)
    Z = f * B / d    (Z = distance camera->point, f focal length in px, B baseline, d disparity)
    A point at depth Z below a camera flying at altitude H is  z = H - Z  above the ground.

``ortho_dtm`` (synthetic/rendered pairs orthorectified onto a DTM; real NEON L1 is surface-orthorectified, journal 389)
    Orthorectification removes the parallax of the *terrain* but not of objects above it.
    A point at height h above the DTM, seen by a camera at altitude H whose nadir is at
    horizontal offset r, is drawn on the ortho grid displaced away from the nadir by
        delta = r * h / (H - h).
    For two frames whose nadir points are separated by the baseline vector B (in metres)
    the displacement difference is independent of r:
        d * gsd = B * h / (H - h)            (d = disparity in pixels along the baseline)
    so that
        h = d * gsd * H / (B + d * gsd)      (exactly 0 for ground pixels).
    Because the terrain is already flat in both frames, z0 (ground) ~ 0 and h = z1 - z0
    reduces to the crown height directly; the ring-median z0 still absorbs any residual
    offset (DTM error, misregistration).

Altitude, baseline and GSD may be given per sample (tensors of shape (B,)) because
every real frame pair has its own baseline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor


def _as_b111(value, like: Tensor, default: float) -> Tensor:
    """Scalar / (B,) tensor -> (B,1,1,1) tensor broadcastable against a (B,1,H,W) map."""
    if value is None:
        return torch.full((like.shape[0], 1, 1, 1), float(default), device=like.device, dtype=like.dtype)
    if not isinstance(value, Tensor):
        return torch.full((like.shape[0], 1, 1, 1), float(value), device=like.device, dtype=like.dtype)
    v = value.to(device=like.device, dtype=like.dtype)
    if v.dim() == 0:
        return v.view(1, 1, 1, 1).expand(like.shape[0], 1, 1, 1)
    return v.view(-1, 1, 1, 1)


@dataclass
class ScaleCalibration:
    model: str = "ortho_dtm"
    altitude_m: float = 1000.0
    gsd_m: float = 0.10
    baseline_m: float = 370.0
    focal_px: float | None = None
    max_height_m: float = 80.0
    offset_height_m: float = 0.0  # height whose disparity the patch-B window is pre-shifted by (0 = no pre-shift)

    def __post_init__(self) -> None:
        if self.model not in ("ortho_dtm", "perspective"):
            raise ValueError(f"unknown calibration model {self.model!r}")
        if self.baseline_m <= 0 or self.altitude_m <= 0 or self.gsd_m <= 0:
            raise ValueError("altitude, gsd and baseline must be positive")

    # ------------------------------------------------------------ helpers
    @property
    def effective_focal_px(self) -> float:
        """Focal length in pixels; for a nadir camera on a ground grid f = H / gsd."""
        return float(self.focal_px) if self.focal_px else self.altitude_m / self.gsd_m

    @property
    def metres_per_pixel_disparity(self) -> float:
        """Small-height linearisation of the ortho_dtm model: h ~ d * gsd * H / B."""
        return self.gsd_m * self.altitude_m / self.baseline_m

    def height_to_disparity(self, h, altitude_m=None, baseline_m=None, gsd_m=None):
        """Inverse mapping (used by the synthetic renderer and the tests); scalars or numpy arrays."""
        H = self.altitude_m if altitude_m is None else altitude_m
        B = self.baseline_m if baseline_m is None else baseline_m
        g = self.gsd_m if gsd_m is None else gsd_m
        if self.model == "ortho_dtm":
            return B * h / ((H - h) * g)
        f = float(self.focal_px) if self.focal_px else H / g
        return f * B / (H - h)

    def disparity_to_height(self, d: Tensor, altitude_m=None, baseline_m=None, gsd_m=None) -> Tensor:
        """Height above ground (metres) for every pixel of a (B,1,H,W) disparity map."""
        H = _as_b111(altitude_m, d, self.altitude_m)
        B = _as_b111(baseline_m, d, self.baseline_m)
        g = _as_b111(gsd_m, d, self.gsd_m)
        if self.model == "ortho_dtm":
            s = d * g
            h = s * H / (B + s)
        else:
            f = _as_b111(self.focal_px, d, 0.0) if self.focal_px else H / g
            d_safe = torch.clamp(d, min=1e-3)
            z = f * B / d_safe  # depth from camera
            h = H - z
        return torch.clamp(h, min=-self.max_height_m, max=self.max_height_m)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_config(cls, geom_cfg) -> "ScaleCalibration":
        return cls(
            model=geom_cfg.model,
            altitude_m=geom_cfg.altitude_m,
            gsd_m=geom_cfg.gsd_m,
            baseline_m=geom_cfg.baseline_m,
            focal_px=geom_cfg.focal_px,
            max_height_m=geom_cfg.max_height_m,
            offset_height_m=float(getattr(geom_cfg, "offset_height_m", 0.0) or 0.0),
        )

    def with_overrides(self, **kw) -> "ScaleCalibration":
        d = self.to_dict()
        d.update({k: v for k, v in kw.items() if v is not None})
        return ScaleCalibration(**d)
