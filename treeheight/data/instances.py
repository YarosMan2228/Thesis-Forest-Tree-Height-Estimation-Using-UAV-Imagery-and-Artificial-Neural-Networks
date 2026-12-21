"""On-disk instance format (thesis 5.4.4).

One tree = one ``.pt`` file holding: patch A (3xSxS float32), patch B (3xSxS
float32), the height label in metres, the plot id, the UTM centroid, the flight
altitude and everything else Stage 3 needs (crown bbox in patch pixels, GSD,
baseline).  A master ``index.csv`` lists all instances with their split.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

INSTANCE_VERSION = 1


@dataclass
class Instance:
    patch_a: Tensor                      # (3,S,S) float32 in [0,1]
    patch_b: Tensor                      # (3,S,S) float32 in [0,1]
    height_m: float                      # label (NEON: 99th pct of lidar CHM in the crown box)
    plot_id: str                         # NEON 1 km tile id (geo_index) or synthetic scene id
    centroid_utm: tuple[float, float]    # crown centroid (easting, northing)
    altitude_m: float                    # flight altitude above ground
    bbox_px: tuple[float, float, float, float]  # crown box in patch-A pixels (x0,y0,x1,y1)
    gsd_m: float
    baseline_m: float                    # |nadir_B - nadir_A|
    baseline_vec_m: tuple[float, float] = (0.0, 0.0)  # after alignment, ~(+B, 0)
    disp_offset_px: float = 0.0          # patch-B window pre-shift along the baseline: d_true = d_net + offset
    site: str = ""
    year: int = 0
    score: float = 1.0
    epsg: int = 0
    source_a: str = ""
    source_b: str = ""
    orientation: str = ""                # alignment ops applied: "" | "T" | "H" | "TH"
    crown_mask: Tensor | None = None     # (S,S) bool, optional
    height_map: Tensor | None = None     # (S,S) float32 reference height map (synthetic), -1 = unknown
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def patch_size(self) -> int:
        return int(self.patch_a.shape[-1])

    def to_payload(self, store_uint8: bool = True) -> dict[str, Any]:
        """Patches are stored as uint8 (source imagery is 8-bit; 4x smaller files) and restored to float32 [0,1]."""
        d = asdict(self)
        if store_uint8:
            d["patch_a"] = (self.patch_a.float().clamp(0, 1) * 255).round().to(torch.uint8).contiguous()
            d["patch_b"] = (self.patch_b.float().clamp(0, 1) * 255).round().to(torch.uint8).contiguous()
        else:
            d["patch_a"] = self.patch_a.contiguous().float()
            d["patch_b"] = self.patch_b.contiguous().float()
        d["crown_mask"] = None if self.crown_mask is None else self.crown_mask.bool().contiguous()
        d["height_map"] = None if self.height_map is None else self.height_map.float().contiguous()
        d["centroid_utm"] = tuple(float(v) for v in self.centroid_utm)
        d["bbox_px"] = tuple(float(v) for v in self.bbox_px)
        d["baseline_vec_m"] = tuple(float(v) for v in self.baseline_vec_m)
        d["version"] = INSTANCE_VERSION
        return d


def save_instance(path: str | Path, inst: Instance) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(inst.to_payload(), path)
    return path


def load_instance(path: str | Path) -> Instance:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    version = payload.pop("version", 0)
    if version != INSTANCE_VERSION:
        raise ValueError(f"{path}: unsupported instance version {version}")
    for k in ("patch_a", "patch_b"):
        if payload[k].dtype == torch.uint8:
            payload[k] = payload[k].float() / 255.0
    return Instance(**payload)
