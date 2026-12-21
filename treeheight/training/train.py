"""Training loop (thesis chapter 6 / 4.7.6).

Adam(W) with lr 1e-4, batch 8 (optionally accumulated), mixed precision,
RAFT-style one-cycle schedule, gradient clipping, checkpoint of the best
validation RMSE, early stopping, CSV + TensorBoard logging.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import torch

from .amp import amp_settings
from tqdm import tqdm

from ..config import Config
from ..data import PairDataset, make_loader
from ..data.dataset import batch_to_device
from ..geometry import ScaleCalibration
from ..losses import build_criterion
from ..models import build_model
from ..utils.seed import resolve_device, seed_everything
from .checkpoint import load_checkpoint, save_checkpoint
from .evaluate import evaluate_split


class _Logger:
    def __init__(self, out_dir: Path):
        self.csv_path = out_dir / "metrics.csv"
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(out_dir / "tb"))
        except Exception:  # tensorboard optional
            self.writer = None
        self._header_written = self.csv_path.exists()

    def scalars(self, tag: str, values: dict[str, float], step: int) -> None:
        if self.writer is not None:
            for k, v in values.items():
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    self.writer.add_scalar(f"{tag}/{k}", float(v), step)

    def epoch_row(self, row: dict) -> None:
        """Append one epoch; if the metric columns changed (e.g. after a resume with newer code), rewrite the
        file with the union of columns so that it stays a valid CSV."""
        import pandas as pd

        if self.csv_path.exists():
            try:
                old = pd.read_csv(self.csv_path)
            except Exception:
                old = pd.read_csv(self.csv_path, on_bad_lines="skip", engine="python")
            if list(old.columns) != list(row.keys()):
                new = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
                new.to_csv(self.csv_path, index=False)
                self._header_written = True
                return
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._header_written:
                w.writeheader()
                self._header_written = True
            w.writerow(row)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()


def _model_kwargs(model, batch: dict) -> dict:
    """Hybrid models take the batch (per-pair calibration for the disparity initialisation); others do not."""
    return {"batch": batch} if getattr(model, "kind", "") == "hybrid" else {}


def train(cfg: Config, log=print) -> dict:
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    if getattr(cfg.train, "cudnn_benchmark", True) and device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.yaml")
    from ..utils.provenance import write_run_meta  # audit 15.09 (journal 213): commit / host / device / index hash per run
    write_run_meta(out_dir, cfg, device, precision=("amp" if cfg.train.amp else "fp32"),
                   extra={"kind": "train", "resume": str(cfg.train.resume or ""), "seed": int(cfg.train.seed)}, log=log)

    shift_prob = float(getattr(cfg.data, "shift_aug_prob", 0.0) or 0.0)
    train_ds = PairDataset(
        cfg.data.root, cfg.data.index_csv, "train", augment=cfg.data.augment, seed=cfg.train.seed,
        shift_prob=shift_prob, shift_max_px=int(getattr(cfg.data, "shift_aug_max_px", 120)),
        calib=ScaleCalibration.from_config(cfg.geometry) if shift_prob > 0 else None,
        stretch_prob=float(getattr(cfg.data, "stretch_aug_prob", 0.0) or 0.0), stretch_max=float(getattr(cfg.data, "stretch_aug_max", 0.25)),
        app_rot_prob=float(getattr(cfg.data, "app_rot_aug_prob", 0.0) or 0.0),
        texture_prob=float(getattr(cfg.data, "texture_aug_prob", 0.0) or 0.0),
        texture_max=float(getattr(cfg.data, "texture_aug_max", 3.0) or 3.0),
    )
    val_ds = PairDataset(cfg.data.root, cfg.data.index_csv, "val", augment=False)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"empty split: train={len(train_ds)} val={len(val_ds)} (root={cfg.data.root})")
    # CPU training: a couple of loader workers keep the (bf16) compute threads fed without competing for all cores
    workers = cfg.data.num_workers if device.type == "cuda" else min(int(cfg.data.num_workers), 2)
    train_loader = make_loader(train_ds, cfg.train.batch_size, shuffle=True, num_workers=workers, drop_last=True)
    val_loader = make_loader(val_ds, cfg.train.batch_size, shuffle=False, num_workers=0)

    steps_per_epoch = len(train_loader) if not cfg.train.max_train_batches else min(len(train_loader), cfg.train.max_train_batches)
    if cfg.train.accumulate_steps < 1:
        raise ValueError("train.accumulate_steps must be at least 1")
    opt_steps_per_epoch = steps_per_epoch // cfg.train.accumulate_steps
    if opt_steps_per_epoch < 1:
        raise ValueError(f"no optimizer updates: {steps_per_epoch} batches with accumulate_steps={cfg.train.accumulate_steps}; "
                         "reduce batch_size/accumulate_steps or increase the training batch limit")
    if steps_per_epoch % cfg.train.accumulate_steps:
        # Preserve the historical optimizer/scheduler recipe, but make its discarded tail visible.
        log(f"warning: {steps_per_epoch % cfg.train.accumulate_steps} trailing batches per epoch have no optimizer update "
            "(incomplete accumulation group)")

    model = build_model(cfg.model, calib=ScaleCalibration.from_config(cfg.geometry)).to(device)
    init_from = getattr(cfg.train, "init_from", "")
    if init_from:
        ckpt = load_checkpoint(init_from, device)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        log(f"initialised weights from {init_from} (missing {len(missing)}, unexpected {len(unexpected)} tensors)")
    calib = ScaleCalibration.from_config(cfg.geometry)
    criterion = build_criterion(cfg, calib)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    total_steps = max(1, opt_steps_per_epoch * cfg.train.epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.train.lr, total_steps=total_steps + 1, pct_start=0.05, anneal_strategy="linear", cycle_momentum=False
    )
    use_amp, amp_dtype = amp_settings(device, bool(cfg.train.amp), bool(getattr(cfg.train, "amp_cpu", True)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    start_epoch, best_rmse, bad_epochs = 0, float("inf"), 0
    if cfg.train.resume:
        ckpt = load_checkpoint(cfg.train.resume, device)
        model.load_state_dict(ckpt["model"])
        if ckpt.get("optimizer"):
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_rmse = float(ckpt["best_rmse"])
        if getattr(cfg.train, "reset_schedule", False):
            # fresh one-cycle over the remaining epochs, starting from the learning rate the run had reached
            remaining = max(1, cfg.train.epochs - start_epoch)
            lr_now = float(optimizer.param_groups[0]["lr"]) or cfg.train.lr
            total_steps = opt_steps_per_epoch * remaining
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=lr_now, total_steps=total_steps + 1, pct_start=0.05, anneal_strategy="linear", cycle_momentum=False
            )
            log(f"schedule reset: one-cycle over {remaining} epochs from lr {lr_now:.2e}")
        elif ckpt.get("scheduler"):
            scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt.get("scaler") and use_amp and device.type == "cuda":
            scaler.load_state_dict(ckpt["scaler"])
        log(f"resumed from {cfg.train.resume} at epoch {start_epoch}")

    # torch.compile after every load_state_dict (journal 198: +33 % per step on the CPU server, first step +200 s of
    # compilation); `run_model` is used for forward passes, `model` (the same parameters) for checkpoints and attributes
    run_model = model
    if bool(getattr(cfg.train, "compile", False)):
        run_model = torch.compile(model)
        log("torch.compile enabled (first step compiles)")

    logger = _Logger(out_dir)
    log(
        f"device={device} params={model.num_parameters():,} train={len(train_ds)} val={len(val_ds)} "
        f"batch={cfg.train.batch_size}x{cfg.train.accumulate_steps} steps/epoch={steps_per_epoch} amp={use_amp} ({amp_dtype if use_amp else 'fp32'}) threads={torch.get_num_threads()}"
    )
    history = []
    global_step = 0
    t_start = time.time()
    for epoch in range(start_epoch, cfg.train.epochs):
        if cfg.model.freeze_encoder_epochs >= 0:
            model.set_encoder_frozen(epoch < cfg.model.freeze_encoder_epochs)
        model.train()
        sums: dict[str, float] = {}
        n_seen = 0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, total=steps_per_epoch, desc=f"epoch {epoch + 1}/{cfg.train.epochs}", leave=False)
        for it, batch in enumerate(pbar):
            if cfg.train.max_train_batches and it >= cfg.train.max_train_batches:
                break
            batch = batch_to_device(batch, device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                # single-image models read the rotated copy directly (journal 249); hybrids pick it from the batch themselves
                pa = batch.get("patch_a_app", batch["patch_a"]) if getattr(model, "kind", "") == "single" else batch["patch_a"]
                out = run_model(pa, batch["patch_b"], **_model_kwargs(model, batch))
                loss, comps = criterion(out, batch)
            if not torch.isfinite(loss):
                log(f"non-finite loss at step {global_step}, skipping batch")
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss / cfg.train.accumulate_steps).backward()
            if (it + 1) % cfg.train.accumulate_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler.last_epoch < total_steps:
                    scheduler.step()
                global_step += 1
            for k in ("total", "height", "flow", "disp_photo", "dense"):
                sums[k] = sums.get(k, 0.0) + float(comps[k])
            n_seen += 1
            if n_seen % cfg.train.log_every == 0:
                pbar.set_postfix({k: f"{v / n_seen:.3f}" for k, v in sums.items() if k in ("total", "height", "flow")})
                logger.scalars("train_step", {k: v / n_seen for k, v in sums.items()}, global_step)

        train_stats = {f"train_{k}": v / max(n_seen, 1) for k, v in sums.items()}
        val_metrics, _ = evaluate_split(run_model, val_loader, criterion, device, use_amp, cfg.train.max_val_batches)
        row = {
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            **train_stats,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "elapsed_min": (time.time() - t_start) / 60.0,
        }
        history.append(row)
        logger.epoch_row(row)
        logger.scalars("train", train_stats, epoch + 1)
        logger.scalars("val", val_metrics, epoch + 1)
        log(
            f"epoch {epoch + 1}: train_total={train_stats.get('train_total', float('nan')):.3f} "
            f"val_rmse={val_metrics['rmse']:.3f} val_mae={val_metrics['mae']:.3f} val_bias={val_metrics['bias']:+.3f} "
            f"val_r2={val_metrics['r2']:.3f} ({row['elapsed_min']:.1f} min)"
        )

        # audit 14.09: write last.pt with the best_rmse that includes this epoch, else a resume can overwrite a better best.pt
        save_checkpoint(out_dir / "last.pt", model, cfg, epoch, min(best_rmse, val_metrics["rmse"]), optimizer, scheduler, scaler)
        if val_metrics["rmse"] < best_rmse:
            best_rmse = val_metrics["rmse"]
            bad_epochs = 0
            save_checkpoint(out_dir / "best.pt", model, cfg, epoch, best_rmse, extra={"val": val_metrics})
        else:
            bad_epochs += 1
            if cfg.train.early_stop_patience and bad_epochs >= cfg.train.early_stop_patience:
                log(f"early stopping after {bad_epochs} epochs without improvement")
                break
        limit = float(getattr(cfg.train, "time_limit_min", 0.0) or 0.0)
        elapsed_min = (time.time() - t_start) / 60.0
        if limit > 0:
            per_epoch = elapsed_min / max(1, len(history))
            if elapsed_min + per_epoch > limit:
                log(f"time limit {limit:.0f} min: stopping after epoch {epoch + 1} ({elapsed_min:.1f} min elapsed); resume with train.resume={out_dir / 'last.pt'}")
                break

    logger.close()
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, default=float)
    return {"best_rmse": best_rmse, "out_dir": str(out_dir), "history": history, "epochs_run": len(history)}
