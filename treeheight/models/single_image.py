"""Single-image (appearance-only) height regression baseline - the "monocular depth / fallback" row of
thesis Table 4.3 and the DINOvTree-style comparison for chapter 7.

The network sees only patch A (no second view, no geometry): a pretrained backbone produces patch tokens, a
learnable query cross-attends to them (as in DINOvTree, Endres et al. 2026) and an MLP regresses the height.
Backbones:
    resnet18 / resnet50          torchvision ImageNet weights (tokens = 8x8 feature-map cells)
    dinov2_small / dinov2_base   timm ``vit_*_patch14_dinov2.lvd142m`` (input resized to 224 px)
"""
from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F
from torch import Tensor, nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class QueryPoolHead(nn.Module):
    """One learnable query attends over the patch tokens; the pooled vector is regressed to a scalar."""

    def __init__(self, dim: int, num_heads: int = 8, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, tokens: Tensor) -> Tensor:  # (B, N, C) -> (B,)
        q = self.query.expand(tokens.shape[0], -1, -1)
        pooled, _ = self.attn(q, self.norm(tokens), self.norm(tokens))
        return self.mlp(pooled[:, 0]).squeeze(-1)


class SingleImageHeightNet(nn.Module):
    def __init__(self, backbone: str = "resnet50", pretrained: bool = True, freeze_backbone: bool = False):
        super().__init__()
        self.backbone_name = backbone
        self.kind = "single"
        if backbone.startswith("resnet"):
            import torchvision

            weights = None
            if pretrained:
                try:
                    weights = {"resnet18": torchvision.models.ResNet18_Weights.DEFAULT, "resnet50": torchvision.models.ResNet50_Weights.DEFAULT}[backbone]
                except KeyError as e:
                    raise ValueError(f"unsupported resnet variant {backbone!r}") from e
            try:
                net = getattr(torchvision.models, backbone)(weights=weights)
            except Exception as e:  # offline
                warnings.warn(f"could not load {backbone} weights ({e}); random init")
                net = getattr(torchvision.models, backbone)(weights=None)
            self.backbone = nn.Sequential(*list(net.children())[:-2])  # -> (B, C, H/32, W/32)
            dim = net.fc.in_features
            self.input_size = None
        elif backbone.startswith("dinov2"):
            try:
                import timm
            except ImportError as e:
                raise ImportError("dinov2 backbones need timm: pip install timm") from e
            name = {"dinov2_small": "vit_small_patch14_dinov2.lvd142m", "dinov2_base": "vit_base_patch14_dinov2.lvd142m"}[backbone]
            try:
                self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=224)
            except Exception as e:
                warnings.warn(f"could not load {name} weights ({e}); random init")
                self.backbone = timm.create_model(name, pretrained=False, num_classes=0, img_size=224)
            dim = self.backbone.num_features
            self.input_size = 224
        else:
            raise ValueError(f"unknown backbone {backbone!r}")
        self.head = QueryPoolHead(dim)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def tokens(self, x: Tensor) -> Tensor:
        x = (x - self.mean) / self.std
        if self.input_size is not None and x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        if self.backbone_name.startswith("resnet"):
            f = self.backbone(x)  # (B, C, h, w)
            return f.flatten(2).transpose(1, 2)
        f = self.backbone.forward_features(x)  # (B, 1 + N, C) with the cls token first
        return f[:, 1:] if f.dim() == 3 else f.flatten(2).transpose(1, 2)

    def forward(self, image_a: Tensor, image_b: Tensor | None = None, **_) -> dict[str, Tensor]:
        return {"height": self.head(self.tokens(image_a))}

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def set_encoder_frozen(self, frozen: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(not frozen)


class SingleImageLoss(nn.Module):
    """BerHu on the regressed height; exposes the same component keys as JointLoss for the trainer."""

    def __init__(self, loss_cfg):
        super().__init__()
        self.cfg = loss_cfg

    def forward(self, outputs: dict, batch: dict, calib=None):
        from ..losses.berhu import berhu_loss

        h = outputs["height"].float()
        target = batch["height_m"].float()
        loss = berhu_loss(h, target, self.cfg.berhu_c)
        zeros = torch.zeros((), device=h.device)
        comps = {"total": loss, "height": loss, "flow": zeros, "disp_photo": zeros, "ground": zeros, "dense": zeros}
        comps["h_pred"] = h.detach()
        comps["z1"] = h.detach()
        comps["z0"] = torch.zeros_like(h)
        return loss, comps
