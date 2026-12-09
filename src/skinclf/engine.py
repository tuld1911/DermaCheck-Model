"""Vòng lặp train/eval: AMP + gradient accumulation + mixup + cosine warmup."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .metrics import compute_metrics
from .tta import tta_probs
from .utils import AverageMeter


def build_scheduler(optimizer, warmup_steps: int, total_steps: int):
    """Cosine decay có warmup tuyến tính, step theo mỗi optimizer-step."""
    warmup_steps = max(warmup_steps, 1)
    total_steps = max(total_steps, warmup_steps + 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model, loader: DataLoader, criterion, optimizer, scaler, scheduler,
    device, cfg, mixup_fn=None, ema=None, channels_last=False,
) -> dict[str, float]:
    model.train()
    from .model import freeze_frozen_bn

    freeze_frozen_bn(model)  # BN đóng băng giữ nguyên running stats

    from .experiments import exp_cfg, exp_loss, is_active

    accum = cfg.train["grad_accum"]
    amp = cfg.train["amp"]
    clip = cfg.train.get("clip_grad_norm", 0.0)
    loss_meter = AverageMeter()
    exp_on = is_active(cfg)
    fine = exp_cfg(cfg)["fine_labels"]
    part_meters: dict[str, AverageMeter] = {}

    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        x = batch[0].to(device, non_blocking=True)
        y = batch[1].to(device, non_blocking=True)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
        if exp_on:
            y_fine, fst = batch[2].to(device), batch[3].to(device)
            target = y_fine if fine else y
            if mixup_fn is not None:
                x, target = mixup_fn(x, target)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss, parts = exp_loss(model, x, y, y_fine, fst, target, criterion, cfg)
                loss = loss / accum
            for k, v in parts.items():
                part_meters.setdefault(k, AverageMeter()).update(v, x.size(0))
            scaler.scale(loss).backward()
            loss_meter.update(loss.item() * accum, x.size(0))
            if (i + 1) % accum == 0:
                if clip and clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)
                scheduler.step()
            continue
        if mixup_fn is not None:
            x, y = mixup_fn(x, y)  # y → soft target [B, C]

        with torch.autocast(device_type=device.type, enabled=amp):
            out = model(x)
            loss = criterion(out, y) / accum

        scaler.scale(loss).backward()
        loss_meter.update(loss.item() * accum, x.size(0))

        if (i + 1) % accum == 0:
            if clip and clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)
            scheduler.step()

    return {"train_loss": loss_meter.avg, "lr": optimizer.param_groups[0]["lr"],
            **{k: round(m.avg, 5) for k, m in part_meters.items()}}


@torch.no_grad()
def evaluate(model, loader: DataLoader, device, tta_enabled: bool, channels_last=False):
    """Trả về (metrics, y_true, y_pred). Dùng cho val (tta off) và test (tta on)."""
    model.eval()
    all_true, all_pred = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
        probs = tta_probs(model, x, tta_enabled)
        all_pred.append(probs.argmax(1).cpu().numpy())
        all_true.append(y.numpy())
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    return compute_metrics(y_true, y_pred), y_true, y_pred


@torch.no_grad()
def predict_probs(model, loader: DataLoader, device, tta_enabled: bool, channels_last=False):
    """Trả về (probs [N, C], y_true [N]) — cần cho AUROC và gộp lớp khi đánh giá ngoài."""
    model.eval()
    all_probs, all_true = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
        all_probs.append(tta_probs(model, x, tta_enabled).cpu().numpy())
        all_true.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_true)
