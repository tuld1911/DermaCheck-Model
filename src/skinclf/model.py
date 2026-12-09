"""Model: EfficientNetV2-S (timm) + progressive unfreezing."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm


def create_model(cfg, num_classes: int) -> nn.Module:
    m = cfg.model
    model = timm.create_model(
        m["name"],
        pretrained=m["pretrained"],
        num_classes=num_classes,
        drop_rate=m.get("drop_rate", 0.0),
        drop_path_rate=m.get("drop_path_rate", 0.0),
    )
    if m.get("grad_checkpointing", False):
        # tiết kiệm VRAM (đổi lấy ~20% thời gian) — cho phép 384px trên 8 GB
        model.set_grad_checkpointing(True)
    return model


def _tail_modules(model: nn.Module) -> list[nn.Module]:
    """Các khối 'đầu ra' luôn được train (trừ khi đóng băng hoàn toàn).

    Tổng quát cho nhiều backbone timm:
      - EfficientNet: conv_head, bn2, classifier
      - ConvNeXt/Swin/ViT: head (gồm norm + fc), fc, norm
    """
    mods = []
    for name in ("conv_head", "bn2", "global_pool", "head", "fc", "norm", "classifier"):
        mod = getattr(model, name, None)
        if isinstance(mod, nn.Module):
            mods.append(mod)
    return mods


def _stage_container(model: nn.Module):
    """Container các stage/block để unfreeze theo tầng — tên khác nhau giữa kiến trúc."""
    for name in ("blocks", "stages", "layers"):
        c = getattr(model, name, None)
        if c is not None and len(c) > 0:
            return c
    # ResNet (timm): layer1..layer4 là thuộc tính rời, không có container chung
    res_layers = [getattr(model, f"layer{i}", None) for i in range(1, 5)]
    if all(isinstance(m, nn.Module) for m in res_layers):
        return nn.ModuleList(res_layers)
    return None


def set_unfreeze(model: nn.Module, level: str) -> None:
    """Đặt requires_grad theo pha.

    level: 'head' | 'lastK' (vd last2) | 'all'
    Với ExpModel (thí nghiệm): áp lên backbone; các head phụ (tông da, projection) luôn được train.
    """
    if hasattr(model, "backbone") and hasattr(model, "aux_modules"):
        set_unfreeze(model.backbone, level)
        for mod in model.aux_modules():
            for p in mod.parameters():
                p.requires_grad_(True)
        return
    for p in model.parameters():
        p.requires_grad_(False)

    if level == "all":
        for p in model.parameters():
            p.requires_grad_(True)
        return

    # luôn mở phần tail (classifier + conv_head/bn2)
    for mod in _tail_modules(model):
        for p in mod.parameters():
            p.requires_grad_(True)

    if level == "head":
        return

    if level.startswith("last"):
        k = int(level[4:])
        blocks = _stage_container(model)
        if blocks is None:
            raise AttributeError("model không có blocks/stages/layers để unfreeze theo stage")
        n = len(blocks)
        for stage in list(blocks)[max(0, n - k):]:
            for p in stage.parameters():
                p.requires_grad_(True)
        return

    raise ValueError(f"unfreeze level lạ: {level}")


def freeze_frozen_bn(model: nn.Module) -> None:
    """Đưa các BatchNorm đã đóng băng về eval() để không cập nhật running stats.

    Gọi SAU model.train() ở mỗi epoch.
    """
    for m in model.modules():
        if isinstance(m, _BatchNorm):
            if not any(p.requires_grad for p in m.parameters(recurse=False)):
                m.eval()


def build_param_groups(model: nn.Module, weight_decay: float):
    """Không áp weight decay lên bias và tham số 1 chiều (norm)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
