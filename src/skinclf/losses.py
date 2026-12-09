"""Focal loss hỗ trợ cả hard-label lẫn soft-label (để dùng chung với mixup)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftFocalLoss(nn.Module):
    """Multi-class focal loss.

    target có thể là:
      - LongTensor [B]          : class index (hard label)
      - FloatTensor [B, C]      : phân phối mềm (mixup/cutmix trả về)

    Công thức: L = -sum_c  w_c * t_c * (1 - p_c)^gamma * log(p_c)
    gamma=0 → cross-entropy có trọng số. weight (alpha) trị mất cân bằng lớp.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Tính loss trong fp32: dưới AMP, log_softmax fp16 dễ ra -inf → 0*-inf = NaN.
        logits = logits.float()
        num_classes = logits.size(1)

        if target.ndim == 1:  # hard label → one-hot (+ label smoothing)
            t = F.one_hot(target, num_classes).float()
            if self.label_smoothing > 0:
                t = t * (1 - self.label_smoothing) + self.label_smoothing / num_classes
        else:  # đã là soft target (mixup) → không smooth thêm
            t = target.float()

        logp = F.log_softmax(logits, dim=1).clamp(min=-100.0)  # chặn -inf
        p = logp.exp()
        focal_factor = (1.0 - p).clamp(min=1e-6, max=1.0).pow(self.gamma)
        loss = -(t * focal_factor * logp)  # [B, C]

        if self.weight is not None:
            loss = loss * self.weight.view(1, -1).float()

        loss = loss.sum(dim=1)  # tổng theo lớp → [B]
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class LogitAdjustedLoss(nn.Module):
    """Logit adjustment khi train (Menon et al., ICLR 2021): cộng τ·log π_c vào logit trước loss.
    Lúc dự đoán dùng logit gốc → bù lại thiên lệch về lớp đa số mà không cần resampling."""

    def __init__(self, base: nn.Module, prior: torch.Tensor, tau: float = 1.0):
        super().__init__()
        self.base = base
        self.register_buffer("adj", tau * torch.log(prior.float().clamp_min(1e-12)))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.base(logits.float() + self.adj.view(1, -1), target)


def set_class_weight(criterion: nn.Module, weight: torch.Tensor | None) -> None:
    """Đổi trọng số lớp giữa chừng (Deferred Re-Weighting, Cao et al. 2019)."""
    target = criterion.base if isinstance(criterion, LogitAdjustedLoss) else criterion
    target.weight = weight


def build_criterion(cfg, weight: torch.Tensor | None):
    loss_cfg = cfg.loss
    if loss_cfg["type"] == "focal":
        return SoftFocalLoss(
            gamma=loss_cfg["gamma"],
            weight=weight,
            label_smoothing=loss_cfg["label_smoothing"],
        )
    if loss_cfg["type"] == "ce":
        return SoftFocalLoss(gamma=0.0, weight=weight, label_smoothing=loss_cfg["label_smoothing"])
    raise ValueError(f"loss.type lạ: {loss_cfg['type']}")
