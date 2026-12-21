"""Hybrid height network: appearance prior + stereo correction with a learned gate (journal 87/90, registry E4).

Two branches see the same pair:
    * ``stereo`` - :class:`JointFlowDisparityNet` (thesis model) -> disparity maps -> tree height ``h_st`` (computed
      by the criterion from the disparity, the crown box and the pair's calibration, exactly as for the thesis model);
    * ``app``    - :class:`SingleImageHeightNet` on patch A only -> ``h_app`` and the pooled appearance feature.
A small gate MLP maps ``[h_app, h_st, |h_app - h_st|, reduced appearance feature]`` to ``alpha in (0, 1)`` and the
final height is ``h = alpha * h_st + (1 - alpha) * h_app``.  The fusion happens in :meth:`fuse`, which the
:class:`HybridLoss` calls once it has ``h_st`` (the model itself cannot compute ``h_st`` - it needs the calibration).

Why: on the training sites the appearance branch is the more accurate one (2.16 m vs 2.57 m), on an unseen site the
stereo branch is (3.43 m vs 4.70 m); a fixed linear blend cannot know which case it is in, the gate can learn it from
the disagreement of the two branches and from the appearance feature itself.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .joint import JointFlowDisparityNet
from .single_image import SingleImageHeightNet


class HybridHeightNet(nn.Module):
    def __init__(
        self,
        variant: str = "large",
        pretrained: str = "C_T_V2",
        corr_levels: int = 4,
        corr_radius: int = 4,
        iters_flow: int = 6,
        iters_disp: int = 8,
        disp_context: str = "full",
        app_backbone: str = "resnet50",
        app_pretrained: bool = True,
        app_freeze: bool = True,
        gate_hidden: int = 64,
        progress: bool = True,
        disp_init: str = "zero",
        calib=None,
        confidence: bool = False,
        disp_res: int = 8,
        app_bn_fixed: bool = False,
    ):
        super().__init__()
        self.kind = "hybrid"
        if disp_init not in ("zero", "appearance"):
            raise ValueError(f"disp_init must be 'zero' or 'appearance', got {disp_init!r}")
        if disp_init == "appearance" and calib is None:
            raise ValueError("disp_init='appearance' needs the ScaleCalibration (calib=...)")
        self.disp_init = disp_init
        self.calib = calib
        self.stereo = JointFlowDisparityNet(
            variant=variant, pretrained=pretrained, corr_levels=corr_levels, corr_radius=corr_radius,
            iters_flow=iters_flow, iters_disp=iters_disp, progress=progress, disp_context=disp_context, disp_res=disp_res,
        )
        self.app = SingleImageHeightNet(backbone=app_backbone, pretrained=app_pretrained, freeze_backbone=False)
        self.app_freeze = app_freeze
        self.app_bn_fixed = app_bn_fixed
        if app_freeze:
            for p in self.app.backbone.parameters():
                p.requires_grad_(False)
        dim = self.app.head.query.shape[-1]
        self.feat_reduce = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, gate_hidden), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(gate_hidden + 3, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)  # alpha = 0.5 at start: plain average of the two branches
        # A4 (journal 188): per-tree MoL parameters from the same input as the gate -> (alpha_mol logit, beta2);
        # start at alpha = 0.88 (mostly the narrow L1 component) and b2 = e * unit, so the loss begins close to L1
        self.conf = None
        if confidence:
            self.conf = nn.Sequential(nn.Linear(gate_hidden + 3, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 2))
            nn.init.zeros_(self.conf[-1].weight)
            with torch.no_grad():
                self.conf[-1].bias.copy_(torch.tensor([2.0, 1.0]))

    # ------------------------------------------------------------------ helpers
    def train(self, mode: bool = True):
        super().train(mode)
        if self.app_bn_fixed:
            for module in self.app.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def encoder_parameters(self):
        yield from self.stereo.encoder_parameters()

    def set_encoder_frozen(self, frozen: bool) -> None:
        self.stereo.set_encoder_frozen(frozen)

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def load_branches(self, stereo_state: dict | None = None, app_state: dict | None = None) -> str:
        msgs = []
        if stereo_state is not None:
            r = self.stereo.load_state_dict(stereo_state, strict=False)
            msgs.append(f"stereo: missing {len(r.missing_keys)}, unexpected {len(r.unexpected_keys)}")
        if app_state is not None:
            r = self.app.load_state_dict(app_state, strict=False)
            msgs.append(f"appearance: missing {len(r.missing_keys)}, unexpected {len(r.unexpected_keys)}")
        return "; ".join(msgs)

    # ------------------------------------------------------------------ forward
    def forward(self, image_a: Tensor, image_b: Tensor, iters_flow: int | None = None, iters_disp: int | None = None, batch: dict | None = None) -> dict:
        # journal 249: with data.app_rot_aug_prob the loader adds patch_a_app (patch A rotated by a random angle) - the appearance
        # branch reads that copy, the stereo branch keeps the baseline-aligned pair
        app_in = batch.get("patch_a_app", image_a) if batch is not None else image_a
        with torch.set_grad_enabled(not self.app_freeze and torch.is_grad_enabled()):
            tokens = self.app.tokens(app_in)  # (B, N, C)
        pooled = tokens.mean(1)
        h_app = self.app.head(tokens)  # (B,)
        d0 = None
        if self.disp_init == "appearance":
            # A1: start the disparity search at the appearance estimate (network disparity = true - pre-shift);
            # detached so the appearance branch is not trained through the stereo loss
            d0 = self.initial_disparity(h_app.detach(), batch)
            # Keep the starting correspondence inside the patch before RAFT casts it to AMP dtype.
            d0 = d0.clamp(-(image_a.shape[-1] - 1), image_a.shape[-1] - 1)
        out = self.stereo(image_a, image_b, iters_flow=iters_flow, iters_disp=iters_disp, disp_init=d0)
        out["height"] = h_app
        out["app_feat"] = self.feat_reduce(pooled)  # (B, gate_hidden)
        out["fuse"] = self.fuse
        out["confidence"] = self.confidence if self.conf is not None else None
        out["disp_init_px"] = d0
        return out

    def initial_disparity(self, h_app: Tensor, batch: dict | None) -> Tensor:
        """h_app (B,) metres -> network disparity (B,) px for each pair's own calibration (altitude, baseline, gsd,
        pre-shift); falls back to the global calibration when the batch carries no per-sample values."""
        h = h_app.float().clamp(min=0.0, max=float(getattr(self.calib, "max_height_m", 80.0)) - 1.0)
        H = batch.get("altitude_m") if batch else None
        B = batch.get("baseline_m") if batch else None
        g = batch.get("gsd_m") if batch else None
        off = batch.get("disp_offset_px") if batch else None
        H = float(self.calib.altitude_m) if H is None else H.to(h)
        B = float(self.calib.baseline_m) if B is None else B.to(h)
        g = float(self.calib.gsd_m) if g is None else g.to(h)
        # A crown at/above the camera has no valid inverse here. Fall back to the zero network start.
        valid = torch.isfinite(h_app) & (h_app.float() < H)
        h = torch.where(valid, h, torch.zeros_like(h))
        if off is None:
            # no per-pair pre-shift known: reconstruct the global one from the calibration (offset_height_m) if present,
            # otherwise 0 -> the start is too far by ~50 px (about +5 m); callers should pass the batch
            oh = float(getattr(self.calib, "offset_height_m", 0.0) or 0.0)
            off = self.calib.height_to_disparity(oh, altitude_m=H, baseline_m=B, gsd_m=g) if oh > 0 else 0.0
        else:
            off = off.to(h)
        d_true = self.calib.height_to_disparity(h, altitude_m=H, baseline_m=B, gsd_m=g)
        return torch.where(valid, torch.nan_to_num(d_true - off, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    @staticmethod
    def _gate_input(h_st: Tensor, h_app: Tensor, app_feat: Tensor) -> Tensor:
        return torch.cat([h_app.unsqueeze(1) / 30.0, h_st.unsqueeze(1) / 30.0, (h_app - h_st).abs().unsqueeze(1) / 30.0, app_feat], dim=1)

    def fuse(self, h_st: Tensor, h_app: Tensor, app_feat: Tensor) -> tuple[Tensor, Tensor]:
        """alpha = gate([h_app, h_st, |diff|, feat]); h = alpha * h_st + (1 - alpha) * h_app.  Heights scaled by 1/30."""
        alpha = torch.sigmoid(self.gate(self._gate_input(h_st, h_app, app_feat))).squeeze(1)
        return alpha * h_st + (1.0 - alpha) * h_app, alpha

    def confidence(self, h_st: Tensor, h_app: Tensor, app_feat: Tensor) -> Tensor:
        """Raw (B, 2) MoL head output [alpha logit, beta2] (A4); see losses/mol.py."""
        return self.conf(self._gate_input(h_st, h_app, app_feat))


class HybridLoss(nn.Module):
    """total = lambda_final * BerHu(h_final) + lambda_app * BerHu(h_app) + lambda_stereo * JointLoss(stereo branch).

    Keeping the two branch losses makes each branch stay a valid height estimator on its own (so the gate chooses
    between two honest answers instead of letting one branch degenerate)."""

    def __init__(self, loss_cfg, geom_cfg, calib=None):
        super().__init__()
        from ..losses.joint import JointLoss

        self.cfg = loss_cfg
        self.stereo_loss = JointLoss(loss_cfg, geom_cfg, calib)
        self.lambda_final = float(getattr(loss_cfg, "lambda_final", 1.0))
        self.lambda_app = float(getattr(loss_cfg, "lambda_app", 0.5))
        self.lambda_stereo = float(getattr(loss_cfg, "lambda_stereo", 1.0))
        self.height_loss = str(getattr(loss_cfg, "height_loss", "berhu"))
        if self.height_loss not in ("berhu", "mol"):
            raise ValueError(f"loss.height_loss must be 'berhu' or 'mol', got {self.height_loss!r}")
        self.mol_unit_m = float(getattr(loss_cfg, "mol_unit_m", 1.0))
        self.mol_beta_max = float(getattr(loss_cfg, "mol_beta_max", 4.0))

    def forward(self, outputs: dict, batch: dict, calib=None):
        from ..losses.berhu import height_bin_weights, weighted_berhu_loss

        total_st, comps = self.stereo_loss(outputs, batch, calib)
        target = batch["height_m"].float()
        h_st = comps["h_pred_grad"].float()
        h_app = outputs["height"].float()
        h_final, alpha = outputs["fuse"](h_st, h_app, outputs["app_feat"].float())
        wts = height_bin_weights(target, getattr(self.cfg, "height_weight_bins", ()), getattr(self.cfg, "height_weights", ()))
        log_space = bool(getattr(self.cfg, "log_height_loss", False))
        conf_fn = outputs.get("confidence")
        sigma = None
        if conf_fn is not None:  # A4 head present: MoL parameters for the fused height (trained only with height_loss=mol)
            from ..losses.mol import mol_nll, mol_params, mol_sigma

            a_mol, beta2 = mol_params(conf_fn(h_st, h_app, outputs["app_feat"].float()).float(), self.mol_beta_max)
            sigma = mol_sigma(a_mol, beta2, self.mol_unit_m)
        if self.height_loss == "mol":
            if conf_fn is None:
                raise ValueError("loss.height_loss=mol needs model.confidence=true (the MoL head)")
            loss_final = mol_nll(h_final, target, a_mol, beta2, self.mol_unit_m, weights=wts)
        else:
            loss_final = weighted_berhu_loss(h_final, target, self.cfg.berhu_c, weights=wts, log_space=log_space)
        loss_app = weighted_berhu_loss(h_app, target, self.cfg.berhu_c, weights=wts, log_space=log_space)
        total = self.lambda_final * loss_final + self.lambda_app * loss_app + self.lambda_stereo * total_st
        comps = dict(comps)
        comps["height"] = loss_final
        comps["app"] = loss_app
        comps["stereo_total"] = total_st
        comps["alpha"] = alpha.detach().mean()
        comps["total"] = total
        comps["h_pred"] = h_final.detach()
        comps["h_stereo"] = h_st.detach()
        comps["h_app"] = h_app.detach()
        if sigma is not None:
            comps["sigma_m"] = sigma.detach()
            comps["mol_alpha"] = a_mol.detach().mean()
        return total, comps
