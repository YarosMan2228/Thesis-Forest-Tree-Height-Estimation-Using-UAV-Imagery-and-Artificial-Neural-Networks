from __future__ import annotations

from pathlib import Path

import torch

from ..config import Config, _merge_dataclass
from ..models import build_model


def save_checkpoint(path: str | Path, model, cfg: Config, epoch: int, best_rmse: float, optimizer=None, scheduler=None, scaler=None, extra: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "config": cfg.to_dict(),
        "epoch": int(epoch),
        "best_rmse": float(best_rmse),
        "optimizer": None if optimizer is None else optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "scaler": None if scaler is None else scaler.state_dict(),
        "extra": extra or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, device="cpu") -> dict:
    return torch.load(Path(path), map_location=device, weights_only=False)


def config_from_checkpoint(ckpt: dict, overrides: list[str] | None = None) -> Config:
    cfg = _merge_dataclass(Config(), ckpt["config"])
    for ov in overrides or []:
        cfg.apply_override(ov)
    return cfg


def model_from_checkpoint(path: str | Path, device="cpu", overrides: list[str] | None = None):
    """Rebuild the network from a checkpoint and load its weights.

    Every weight comes from the checkpoint (strict load), so the rebuild neither downloads pretrained weights nor
    reads the hybrid's branch-initialisation checkpoints (journal 365: a frozen checkpoint must be evaluable on a
    machine without runs/multi5_baseline_v1 and runs/single_image_multi5).  The returned config keeps the original
    values for provenance."""
    ckpt = load_checkpoint(path, device)
    cfg = config_from_checkpoint(ckpt, overrides)
    build_cfg = cfg.model
    init_keys = [k for k in ("pretrained", "app_pretrained", "stereo_init", "app_init") if hasattr(build_cfg, k)]
    saved = {k: getattr(build_cfg, k) for k in init_keys}
    from ..geometry import ScaleCalibration

    try:
        for k in init_keys:
            setattr(build_cfg, k, "")
        model = build_model(build_cfg, progress=False, calib=ScaleCalibration.from_config(cfg.geometry))
    finally:
        for k, v in saved.items():
            setattr(build_cfg, k, v)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg, ckpt
