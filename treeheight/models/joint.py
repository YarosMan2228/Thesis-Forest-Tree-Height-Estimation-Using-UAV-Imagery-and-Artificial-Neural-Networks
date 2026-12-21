"""Stage 2 - joint optical flow + stereo disparity network (thesis 4.7.3).

Architecture
------------
* one **shared feature encoder** (RAFT residual CNN, 1/8 resolution) applied to
  both patches, plus the RAFT context encoder applied to patch A;
* a **flow head**: 4-D all-pairs correlation pyramid + GRU update block
  (standard RAFT, initialised from the torchvision FlyingChairs/FlyingThings3D weights);
* a **disparity head**: 1-D correlation pyramid along the baseline axis + its
  own GRU update block (RAFT-Stereo formulation).  Its motion encoder, GRU and
  upsampling mask are initialised from the pretrained flow update block; only
  the first correlation projection (different input width) and the 1-channel
  disparity head start from the flow weights' x-channel.

Outputs
-------
``forward`` returns ``{"flow": [F_1..F_n], "disp": [D_1..D_m]}`` with every
refinement iteration upsampled to full resolution; ``flow`` tensors are
(B,2,H,W) in pixels (A -> B), ``disp`` tensors are (B,1,H,W) pixels with the
convention  x_B = x_A - d  (positive for points above the ground when the
baseline points along +x, see ``treeheight.geometry.calib``).
"""
from __future__ import annotations

import copy
import warnings

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.models.optical_flow import Raft_Large_Weights, Raft_Small_Weights, raft_large, raft_small
from torchvision.ops.misc import Conv2dNormActivation

from ._utils import make_coords_grid, normalize_image, upsample_flow
from .corr1d import Corr1DBlock


def build_base_raft(variant: str = "large", pretrained: str = "C_T_V2", progress: bool = True):
    """torchvision RAFT with (optionally) pretrained weights; falls back to random init offline."""
    if variant == "large":
        fn, enum = raft_large, Raft_Large_Weights
    elif variant == "small":
        fn, enum = raft_small, Raft_Small_Weights
    else:
        raise ValueError(f"unknown RAFT variant {variant!r} (large|small)")
    if pretrained:
        try:
            weights = getattr(enum, pretrained)
        except AttributeError as e:
            raise ValueError(f"unknown pretrained weights {pretrained!r} for raft_{variant}") from e
        try:
            return fn(weights=weights, progress=progress)
        except Exception as e:  # no internet / corrupted cache
            warnings.warn(f"could not load pretrained RAFT weights ({e}); using random initialisation")
    return fn(weights=None)


class DisparityHead(nn.Module):
    """Predicts the disparity update (1 channel) from the GRU hidden state."""

    def __init__(self, in_channels: int, hidden_size: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_size, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_size, 1, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv2(F.relu(self.conv1(x)))


def _make_disparity_update_block(flow_update: nn.Module, in_channels_corr: int) -> nn.Module:
    """Copy of the (pretrained) flow update block adapted to 1-D correlation features and 1-ch output."""
    upd = copy.deepcopy(flow_update)
    old_conv = upd.motion_encoder.convcorr1[0]
    upd.motion_encoder.convcorr1 = Conv2dNormActivation(
        in_channels_corr, old_conv.out_channels, norm_layer=None, kernel_size=1
    )
    flow_head = upd.flow_head
    head = DisparityHead(flow_head.conv1.in_channels, flow_head.conv1.out_channels)
    with torch.no_grad():
        head.conv1.weight.copy_(flow_head.conv1.weight)
        head.conv1.bias.copy_(flow_head.conv1.bias)
        head.conv2.weight.copy_(flow_head.conv2.weight[:1])
        head.conv2.bias.copy_(flow_head.conv2.bias[:1])
    upd.flow_head = head
    return upd


class JointFlowDisparityNet(nn.Module):
    def __init__(
        self,
        variant: str = "large",
        pretrained: str = "C_T_V2",
        corr_levels: int = 4,
        corr_radius: int = 4,
        iters_flow: int = 12,
        iters_disp: int = 12,
        progress: bool = True,
        disp_context: str = "full",
        disp_res: int = 8,
    ):
        super().__init__()
        if int(disp_res) not in (8, 4):
            raise ValueError(f"disp_res must be 8 or 4, got {disp_res!r}")
        self.disp_res = int(disp_res)
        if disp_context not in ("full", "zero"):
            raise ValueError(f"disp_context must be 'full' or 'zero', got {disp_context!r}")
        base = build_base_raft(variant, pretrained, progress)
        self.variant = variant
        self.iters_flow = iters_flow
        self.iters_disp = iters_disp
        self.disp_context = disp_context

        # shared encoders
        self.feature_encoder = base.feature_encoder
        self.context_encoder = base.context_encoder
        self.hidden_state_size = base.update_block.hidden_state_size

        # flow branch (pretrained RAFT)
        self.flow_corr = base.corr_block
        self.flow_update = base.update_block
        self.flow_mask = base.mask_predictor

        # disparity branch (RAFT-Stereo style, initialised from the flow branch)
        self.disp_corr = Corr1DBlock(num_levels=corr_levels, radius=corr_radius)
        self.disp_update = _make_disparity_update_block(base.update_block, self.disp_corr.out_channels)
        self.disp_mask = copy.deepcopy(base.mask_predictor) if base.mask_predictor is not None else None
        # 1/4-resolution disparity head (journal 249; RAFT-Stereo Sec. 3 runs its correlation volume at 1/4): the encoder's
        # layer2 output (1/4, c4 channels) is projected to the feature width and ADDED to the bilinearly upsampled 1/8 features.
        # The projection starts at zero, so a checkpoint trained at 1/8 gives exactly its own correlation (interpolated) on the
        # finer grid at the first step and the fine detail is learned from there.
        self.disp_proj = None
        if self.disp_res == 4:
            fe = self.feature_encoder
            with torch.no_grad():
                was_training = fe.training
                fe.eval()
                c4 = fe.layer2(fe.layer1(fe.convnormrelu(torch.zeros(1, 3, 32, 32)))).shape[1]
                fe.train(was_training)
            self.disp_proj = nn.Conv2d(c4, fe.conv.out_channels, kernel_size=1)
            nn.init.zeros_(self.disp_proj.weight)
            nn.init.zeros_(self.disp_proj.bias)

    # ------------------------------------------------------------------ utils
    def encoder_parameters(self):
        yield from self.feature_encoder.parameters()
        yield from self.context_encoder.parameters()

    def set_encoder_frozen(self, frozen: bool) -> None:
        for p in self.encoder_parameters():
            p.requires_grad_(not frozen)

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        image_a: Tensor,
        image_b: Tensor,
        iters_flow: int | None = None,
        iters_disp: int | None = None,
        disp_init: Tensor | None = None,
    ) -> dict[str, list[Tensor]]:
        """``disp_init``: optional (B,) or (B,1,H/8,W/8) network disparity used as the starting point of the disparity
        GRU instead of zero (A1: the lookup radius covers only +-corr_radius cells per iteration, so tall crowns whose
        disparity is far from the pre-shift are unreachable from d = 0; cf. FoundationStereo Sec. 3, SEA-RAFT Sec. 3.2)."""
        iters_flow = self.iters_flow if iters_flow is None else iters_flow
        iters_disp = self.iters_disp if iters_disp is None else iters_disp

        b, _, h, w = image_a.shape
        if image_b.shape != image_a.shape:
            raise ValueError("image_a and image_b must have the same shape")
        if h % 8 or w % 8:
            raise ValueError(f"input H and W must be divisible by 8, got {(h, w)}")

        a = normalize_image(image_a)
        bb = normalize_image(image_b)

        fe = self.feature_encoder  # torchvision FeatureEncoder.forward = convnormrelu -> layer1 -> layer2 -> layer3 -> conv
        x = fe.layer1(fe.convnormrelu(torch.cat([a, bb], dim=0)))
        x4 = fe.layer2(x)  # 1/4 resolution
        fmaps = fe.conv(fe.layer3(x4))  # 1/8 resolution
        f1, f2 = torch.chunk(fmaps, 2, dim=0)

        ctx = self.context_encoder(a)
        hidden, context = torch.split(ctx, [self.hidden_state_size, ctx.shape[1] - self.hidden_state_size], dim=1)
        hidden = torch.tanh(hidden)
        context = F.relu(context)

        h8, w8 = h // 8, w // 8
        coords0 = make_coords_grid(b, h8, w8, device=f1.device).to(f1.dtype)

        flows: list[Tensor] = []
        if iters_flow > 0:
            self.flow_corr.build_pyramid(f1, f2)
            coords1 = coords0.clone()
            hid = hidden
            for _ in range(iters_flow):
                coords1 = coords1.detach()
                corr = self.flow_corr.index_pyramid(centroids_coords=coords1)
                flow = coords1 - coords0
                hid, delta = self.flow_update(hid, context, corr, flow)
                coords1 = coords1 + delta
                mask = None if self.flow_mask is None else self.flow_mask(hid)
                flows.append(upsample_flow(coords1 - coords0, mask))

        disps: list[Tensor] = []
        if iters_disp > 0:
            r = self.disp_res
            if r == 4:
                up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=True)
                f1_4, f2_4 = torch.chunk(x4, 2, dim=0)
                g1, g2 = up(f1) + self.disp_proj(f1_4), up(f2) + self.disp_proj(f2_4)
                hidden_d, context_d = up(hidden), up(context)
                coords_d = make_coords_grid(b, h // 4, w // 4, device=f1.device).to(f1.dtype)
            else:
                g1, g2, hidden_d, context_d, coords_d = f1, f2, hidden, context, coords0
            self.disp_corr.build_pyramid(g1, g2)
            disp = torch.zeros(b, 1, h // r, w // r, device=f1.device, dtype=f1.dtype)
            if disp_init is not None:
                d0 = disp_init.to(device=f1.device, dtype=f1.dtype)
                if d0.dim() != 1 and d0.shape[-1] != w // r:
                    d0 = F.interpolate(d0, size=(h // r, w // r), mode="bilinear", align_corners=True)
                disp = disp + (d0.view(-1, 1, 1, 1) if d0.dim() == 1 else d0) / float(r)  # full-res px -> 1/r-res cells
            if self.disp_context == "zero":
                # the disparity branch must not see patch A's appearance (journal 37: the network learned to guess
                # the height from the crown's look instead of matching); only the 1-D correlation and the current
                # disparity drive the update
                hid, ctx_d = torch.zeros_like(hidden_d), torch.zeros_like(context_d)
            else:
                hid, ctx_d = hidden_d, context_d
            for _ in range(iters_disp):
                disp = disp.detach()
                corr = self.disp_corr.index_pyramid(coords_d[:, :1] - disp)  # x_B = x_A - d
                hid, delta = self.disp_update(hid, ctx_d, corr, torch.cat([disp, torch.zeros_like(disp)], dim=1))
                disp = disp + delta
                if r == 8:
                    mask = None if self.disp_mask is None else self.disp_mask(hid)
                    disps.append(upsample_flow(disp, mask))
                else:
                    disps.append(upsample_flow(disp, None, factor=4))

        return {"flow": flows, "disp": disps}


def build_model(model_cfg, progress: bool = True, calib=None):
    """Construct the network from a :class:`treeheight.config.ModelConfig`.

    ``model.kind == "joint"`` -> :class:`JointFlowDisparityNet` (thesis model);
    ``model.kind == "single"`` -> :class:`treeheight.models.single_image.SingleImageHeightNet` (appearance-only baseline).
    """
    kind = getattr(model_cfg, "kind", "joint")
    if kind == "single":
        from .single_image import SingleImageHeightNet

        return SingleImageHeightNet(
            backbone=model_cfg.backbone, pretrained=bool(model_cfg.pretrained), freeze_backbone=model_cfg.freeze_encoder_epochs < 0
        )
    if kind == "hybrid":
        from ..training.checkpoint import load_checkpoint
        from .hybrid import HybridHeightNet

        net = HybridHeightNet(
            variant=model_cfg.variant, pretrained=model_cfg.pretrained, corr_levels=model_cfg.corr_levels,
            corr_radius=model_cfg.corr_radius, iters_flow=model_cfg.iters_flow, iters_disp=model_cfg.iters_disp,
            disp_context=getattr(model_cfg, "disp_context", "full"), app_backbone=getattr(model_cfg, "app_backbone", "resnet50"),
            app_pretrained=bool(getattr(model_cfg, "app_pretrained", "1")), app_freeze=bool(getattr(model_cfg, "app_freeze", True)),
            gate_hidden=int(getattr(model_cfg, "gate_hidden", 64)), progress=progress,
            app_bn_fixed=bool(getattr(model_cfg, "app_bn_fixed", False)),
            disp_init=getattr(model_cfg, "disp_init", "zero"), calib=calib,
            confidence=bool(getattr(model_cfg, "confidence", False)), disp_res=int(getattr(model_cfg, "disp_res", 8)),
        )
        st = getattr(model_cfg, "stereo_init", "") or ""
        ap = getattr(model_cfg, "app_init", "") or ""
        if st or ap:
            msg = net.load_branches(load_checkpoint(st)["model"] if st else None, load_checkpoint(ap)["model"] if ap else None)
            print(f"hybrid branches initialised: {msg}")
        return net
    if kind != "joint":
        raise ValueError(f"unknown model.kind {kind!r} (joint|single|hybrid)")
    return JointFlowDisparityNet(
        variant=model_cfg.variant,
        pretrained=model_cfg.pretrained,
        corr_levels=model_cfg.corr_levels,
        corr_radius=model_cfg.corr_radius,
        iters_flow=model_cfg.iters_flow,
        iters_disp=model_cfg.iters_disp,
        progress=progress,
        disp_context=getattr(model_cfg, "disp_context", "full"),
        disp_res=int(getattr(model_cfg, "disp_res", 8)),
    )
