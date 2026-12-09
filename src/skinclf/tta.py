"""Test-time augmentation: trung bình softmax qua [gốc, hflip, vflip]."""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def tta_probs(model: torch.nn.Module, x: torch.Tensor, enabled: bool) -> torch.Tensor:
    """Trả về xác suất trung bình (đã softmax) — cheap TTA ở mức tensor."""
    if not enabled:
        return F.softmax(model(x).float(), dim=1)
    views = [x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2])]  # gốc, ngang, dọc
    probs = None
    for v in views:
        p = F.softmax(model(v).float(), dim=1)
        probs = p if probs is None else probs + p
    return probs / len(views)
