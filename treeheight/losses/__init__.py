from .berhu import berhu_loss
from .joint import JointLoss
from .photometric import photometric_loss, ssim_dissimilarity, warp_with_disparity, warp_with_flow


def build_criterion(cfg, calib=None):
    """Loss matching ``cfg.model.kind``: JointLoss for the thesis model, BerHu-only for the single-image baseline."""
    kind = getattr(cfg.model, "kind", "joint")
    if kind == "single":
        from ..models.single_image import SingleImageLoss

        return SingleImageLoss(cfg.loss)
    if kind == "hybrid":
        from ..models.hybrid import HybridLoss

        return HybridLoss(cfg.loss, cfg.geometry, calib)
    return JointLoss(cfg.loss, cfg.geometry, calib)


__all__ = [
    "berhu_loss",
    "build_criterion",
    "JointLoss",
    "photometric_loss",
    "ssim_dissimilarity",
    "warp_with_flow",
    "warp_with_disparity",
]
