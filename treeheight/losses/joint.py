"""Training objective (thesis 4.7.5):  L = L_height + lambda * L_flow.

* ``L_height`` - BerHu between the predicted tree height h = z1 - z0 (computed
  from every disparity refinement iteration, RAFT-style exponentially weighted
  with ``sequence_gamma``) and the NEON height label.
* ``L_flow``   - photometric SSIM + L1 reconstruction of patch A from patch B
  warped with the predicted flow (self-supervised, no flow labels needed).
* optional ``L_disp_photo`` - the same photometric term applied to the disparity
  head (dense self-supervision that complements the single scalar label).
* optional ``L_dense`` - L1 between the per-pixel height map and a reference
  height map when the batch provides one (synthetic data only).
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from ..geometry import ScaleCalibration, height_map_from_disparity, tree_height
from .berhu import berhu_loss, height_bin_weights, weighted_berhu_loss
from .photometric import photometric_loss, ssim_dissimilarity, warp_with_disparity


def sequence_weights(n: int, gamma: float, device=None) -> Tensor:
    w = torch.tensor([gamma ** (n - 1 - i) for i in range(n)], device=device, dtype=torch.float32)
    return w / w.sum()


def batch_calibration_kwargs(batch: dict) -> dict:
    """Per-sample altitude / baseline / GSD tensors carried by the dataset (if present)."""
    return {
        "altitude_m": batch.get("altitude_m"),
        "baseline_m": batch.get("baseline_m"),
        "gsd_m": batch.get("gsd_m"),
        "offset_px": batch.get("disp_offset_px"),
    }


class JointLoss(nn.Module):
    def __init__(self, loss_cfg, geom_cfg, calib: ScaleCalibration | None = None):
        super().__init__()
        self.cfg = loss_cfg
        self.geom = geom_cfg
        self.calib = calib or ScaleCalibration.from_config(geom_cfg)

    def heights_from_disparity(self, disp: Tensor, batch: dict, calib: ScaleCalibration | None = None):
        calib = calib or self.calib
        return tree_height(
            disp,
            batch["bbox_px"],
            calib,
            z1_region=self.geom.z1_region,
            top_fraction=self.geom.top_fraction,
            top_percentile=self.geom.top_percentile,
            ring_px=self.geom.ring_px,
            crown_mask=batch.get("crown_mask"),
            z0_mode=getattr(self.geom, "z0_mode", "ring_median"),
            ring_percentile=getattr(self.geom, "ring_percentile", 10.0),
            **batch_calibration_kwargs(batch),
        )

    def forward(self, outputs: dict[str, list[Tensor]], batch: dict, calib: ScaleCalibration | None = None):
        calib = calib or self.calib
        img_a = batch["patch_a"].float()
        img_b = batch["patch_b"].float()
        target = batch["height_m"].float()
        device = img_a.device
        comps: dict[str, Tensor] = {}

        disps = outputs["disp"]
        flows = outputs["flow"]

        # ---- main term: BerHu on h = z1 - z0 over the disparity iterations
        loss_height = torch.zeros((), device=device)
        loss_ground = torch.zeros((), device=device)
        lam_ground = float(getattr(self.cfg, "lambda_ground", 0.0))
        h_last = z1_last = z0_last = None
        if disps:
            w = sequence_weights(len(disps), self.cfg.sequence_gamma, device)
            for i, disp in enumerate(disps):
                h, z1, z0 = self.heights_from_disparity(disp.float(), batch, calib)
                loss_height = loss_height + w[i] * weighted_berhu_loss(
                    h, target, self.cfg.berhu_c,
                    weights=height_bin_weights(target, getattr(self.cfg, "height_weight_bins", ()), getattr(self.cfg, "height_weights", ())),
                    log_space=bool(getattr(self.cfg, "log_height_loss", False)),
                )
                if lam_ground > 0:  # h = z1 - z0 is invariant to a constant disparity offset; pin the ground to 0
                    loss_ground = loss_ground + w[i] * z0.abs().mean()
                h_last, z1_last, z0_last = h, z1, z0
        comps["height"] = loss_height
        comps["ground"] = loss_ground

        # ---- auxiliary term: photometric flow reconstruction
        loss_flow = torch.zeros((), device=device)
        if flows and self.cfg.lambda_flow > 0:
            w = sequence_weights(len(flows), self.cfg.sequence_gamma, device)
            for i, flow in enumerate(flows):
                loss_flow = loss_flow + w[i] * photometric_loss(img_a, img_b, flow.float(), self.cfg.ssim_alpha)
        comps["flow"] = loss_flow

        # ---- optional dense self-supervision of the disparity head
        loss_disp_photo = torch.zeros((), device=device)
        lam_dp = float(getattr(self.cfg, "lambda_disp_photo", 0.0))
        if disps and lam_dp > 0:
            w = sequence_weights(len(disps), self.cfg.sequence_gamma, device)
            for i, disp in enumerate(disps):
                warped, valid = warp_with_disparity(img_b, disp.float())
                l1 = (img_a - warped).abs().mean(1, keepdim=True)
                dssim = ssim_dissimilarity(img_a, warped).mean(1, keepdim=True)
                per_pixel = self.cfg.ssim_alpha * dssim + (1 - self.cfg.ssim_alpha) * l1
                valid = valid.to(per_pixel.dtype)
                loss_disp_photo = loss_disp_photo + w[i] * (per_pixel * valid).sum() / valid.sum().clamp(min=1.0)
        comps["disp_photo"] = loss_disp_photo

        # ---- optional dense height supervision (synthetic reference height map)
        loss_dense = torch.zeros((), device=device)
        if disps and self.cfg.lambda_dense > 0 and "height_map" in batch:
            ref = batch["height_map"].float()
            if ref.dim() == 3:
                ref = ref.unsqueeze(1)
            pred_map = height_map_from_disparity(disps[-1].float(), calib, **batch_calibration_kwargs(batch))
            valid = (ref >= 0).float()
            loss_dense = ((pred_map - ref).abs() * valid).sum() / valid.sum().clamp(min=1.0)
        comps["dense"] = loss_dense

        total = (
            loss_height
            + self.cfg.lambda_flow * loss_flow
            + lam_dp * loss_disp_photo
            + lam_ground * loss_ground
            + self.cfg.lambda_dense * loss_dense
        )
        comps["total"] = total
        if h_last is not None:
            comps["h_pred_grad"] = h_last  # non-detached: the hybrid model fuses it with the appearance branch
            comps["h_pred"] = h_last.detach()
            comps["z1"] = z1_last.detach()
            comps["z0"] = z0_last.detach()
        return total, comps
