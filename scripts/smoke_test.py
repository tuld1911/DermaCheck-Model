#!/usr/bin/env python3
"""Smoke test: chạy toàn bộ pipeline trên dữ liệu ngẫu nhiên (CPU, không tải weights).

Mục đích: verify code chạy được end-to-end (model, focal loss, mixup, AMP path,
gradient accumulation, EMA, progressive unfreeze, TTA, metrics) TRƯỚC khi mang
sang máy RTX 4060. Không kiểm tra accuracy.

  python scripts/smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinclf.config import Config
from skinclf.engine import build_scheduler, evaluate, train_one_epoch
from skinclf.losses import build_criterion
from skinclf.model import build_param_groups, create_model, set_unfreeze
from skinclf.utils import count_params, get_device, set_seed


class RandomImages(Dataset):
    def __init__(self, n, img_size, num_classes):
        self.n, self.s, self.c = n, img_size, num_classes

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.randn(3, self.s, self.s), i % self.c


def main() -> None:
    set_seed(0)
    device = get_device()
    if device.type == "mps":
        device = torch.device("cpu")  # tránh op chưa hỗ trợ trên MPS
    print(f"[smoke] device={device}")

    num_classes, img_size = 4, 64
    cfg = Config(
        seed=0,
        data={"img_size": img_size, "sampler": "none", "num_workers": 0,
              "splits_dir": "x", "classes_json": "x"},
        model={"name": "tf_efficientnetv2_s", "pretrained": False,
               "drop_rate": 0.2, "drop_path_rate": 0.1, "grad_checkpointing": False},
        train={"batch_size": 4, "grad_accum": 2, "amp": False, "channels_last": False,
               "clip_grad_norm": 1.0, "ema": True, "ema_decay": 0.99},
        optim={"weight_decay": 0.05, "betas": [0.9, 0.999]},
        loss={"type": "focal", "gamma": 2.0, "label_smoothing": 0.1, "class_weight": "none"},
        mixup={"enabled": True, "mixup_alpha": 0.2, "cutmix_alpha": 1.0,
               "prob": 1.0, "switch_prob": 0.5},
        tta={"enabled": True},
    )

    ds = RandomImages(16, img_size, num_classes)
    loader = DataLoader(ds, batch_size=4, shuffle=True, drop_last=True)

    model = create_model(cfg, num_classes).to(device)
    total, _ = count_params(model)
    print(f"[smoke] model params={total/1e6:.1f}M")

    # progressive unfreeze phải chạy trên đúng kiến trúc
    for lvl in ["head", "last2", "all"]:
        set_unfreeze(model, lvl)
        _, tr = count_params(model)
        print(f"[smoke] unfreeze={lvl:5s} trainable={tr/1e6:.2f}M")

    from timm.data import Mixup
    mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0, prob=1.0, switch_prob=0.5,
                     mode="batch", label_smoothing=0.1, num_classes=num_classes)

    from timm.utils import ModelEmaV3 as EMA
    ema = EMA(model, decay=0.99)

    criterion = build_criterion(cfg, None).to(device)
    optimizer = torch.optim.AdamW(build_param_groups(model, 0.05), lr=1e-3)
    scheduler = build_scheduler(optimizer, warmup_steps=1, total_steps=4)
    scaler = torch.amp.GradScaler(enabled=False)

    out = train_one_epoch(model, loader, criterion, optimizer, scaler, scheduler,
                          device, cfg, mixup_fn=mixup_fn, ema=ema, channels_last=False)
    print(f"[smoke] train_one_epoch OK  loss={out['train_loss']:.3f}")

    m, yt, yp = evaluate(ema.module, loader, device, tta_enabled=True)
    print(f"[smoke] evaluate OK  metrics={ {k: round(v,3) for k,v in m.items()} }")

    # kiểm focal loss với soft target (mixup) và hard target
    logits = torch.randn(4, num_classes)
    assert criterion(logits, torch.tensor([0, 1, 2, 3])).item() > 0
    soft = torch.softmax(torch.randn(4, num_classes), 1)
    assert criterion(logits, soft).item() > 0
    print("[smoke] focal loss hard+soft OK")

    print("\n✅ SMOKE TEST PASSED — pipeline sẵn sàng mang sang RTX 4060.")


if __name__ == "__main__":
    main()
