"""Các hướng cải thiện khả năng tổng quát hoá (thí nghiệm sau luận văn, DDI chỉ dùng để test).

Bật qua mục `exp:` trong config (mặc định tắt hết → train y hệt recipe gốc):

  fine_labels        (Esteva et al. 2017) train trên nhãn bệnh chi tiết (cột diag, 114 bệnh) rồi cộng xác suất
                     về 3 nhóm. Đánh giá / chọn checkpoint vẫn trên 3 nhóm.
  tone_confusion     (FairDisCo, Du et al. 2022) nhánh tông da: head đoán FST học trên đặc trưng đã tách
                     gradient; encoder bị phạt nếu head đó đoán được tông da (loss về phân phối đều).
  supcon             (FairDisCo) supervised contrastive trên 3 nhóm: cùng nhóm bệnh kéo lại gần, bất kể tông da.
  color_consistency  (CIRCLe bản nhẹ, Pakzad et al. 2022) đổi màu da của ảnh trong không gian CIE-Lab
                     (tối hơn / vàng hơn hoặc sáng hơn) và ép đặc trưng của 2 ảnh giống nhau — thay StarGAN
                     bằng phép biến đổi màu, nên đổi màu cả vùng tổn thương (giới hạn đã biết).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
N_TONES = 6  # FST 1..6; 0 = không rõ → không tính loss tông da


def exp_cfg(cfg) -> dict:
    e = dict(fine_labels=False, coarse_weight=0.0, tone_confusion=0.0, tone_ce=1.0, supcon=0.0,
             supcon_temp=0.1, color_consistency=0.0, color_cls=0.5, color_strength=1.0)
    e.update(getattr(cfg, "exp", None) or {})
    return e


def is_active(cfg) -> bool:
    e = exp_cfg(cfg)
    return bool(e["fine_labels"] or e["tone_confusion"] or e["supcon"] or e["color_consistency"])


class ExpModel(nn.Module):
    """Bọc backbone timm: forward(x) luôn trả logit 3 nhóm → val / test / TTA / Grad-CAM dùng như cũ.

    Với nhãn chi tiết: logit 3 nhóm = log(softmax(logit bệnh) @ M), M[bệnh, nhóm] = 1 nếu bệnh thuộc nhóm.
    """

    def __init__(self, backbone: nn.Module, fine_to_coarse: list[int] | None = None, n_coarse: int = 3,
                 tone_head: bool = False, proj_head: bool = False):
        super().__init__()
        self.backbone = backbone
        if fine_to_coarse is not None:
            m = torch.zeros(len(fine_to_coarse), n_coarse)
            m[torch.arange(len(fine_to_coarse)), torch.tensor(fine_to_coarse)] = 1.0
            self.register_buffer("agg", m)
        else:
            self.agg = None
        d = backbone.num_features
        self.tone_head = nn.Linear(d, N_TONES) if tone_head else None
        self.proj_head = nn.Sequential(nn.Linear(d, 512), nn.ReLU(inplace=True), nn.Linear(512, 128)) if proj_head else None

    def aux_modules(self) -> list[nn.Module]:
        return [m for m in (self.tone_head, self.proj_head) if m is not None]

    def coarse_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.agg is None:
            return logits
        p = F.softmax(logits.float(), dim=1) @ self.agg
        return torch.log(p.clamp_min(1e-8))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.forward_head(self.backbone.forward_features(x), pre_logits=True)

    def forward_train(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(logit của backbone — bệnh chi tiết hoặc 3 nhóm, đặc trưng pre-logit)."""
        f = self.features(x)
        return self.backbone.get_classifier()(f), f

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.coarse_logits(self.backbone(x))


# ----------------------------------------------------------------------------- losses
def supcon_loss(z: torch.Tensor, y: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    """Supervised contrastive (Khosla et al. 2020) — z chưa chuẩn hoá [B, D], y nhãn cứng [B].
    Tính hoàn toàn ở fp32 (dưới AMP, matmul fp16 làm tràn giá trị che −1e9)."""
    with torch.autocast(device_type=z.device.type, enabled=False):
        return _supcon(z.float(), y, temp)


def _supcon(z: torch.Tensor, y: torch.Tensor, temp: float) -> torch.Tensor:
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / temp
    b = z.size(0)
    self_mask = torch.eye(b, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)
    pos = (y.view(-1, 1) == y.view(1, -1)) & ~self_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    valid = n_pos > 0
    if not valid.any():
        return z.sum() * 0.0
    loss = -(log_prob * pos).sum(1)[valid] / n_pos[valid]
    return loss.mean()


def tone_losses(model: ExpModel, f: torch.Tensor, fst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(L_tone: head học đoán FST trên đặc trưng đã detach, L_conf: encoder làm head đoán thành phân phối đều)."""
    with torch.autocast(device_type=f.device.type, enabled=False):
        return _tone_losses(model.tone_head, f.float(), fst)


def _tone_losses(head: nn.Module, f: torch.Tensor, fst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    known = fst > 0
    logits_det = head(f.detach())
    l_tone = F.cross_entropy(logits_det[known], fst[known] - 1) if known.any() else f.sum() * 0.0
    logits_enc = F.linear(f, head.weight.detach(), head.bias.detach())
    l_conf = -F.log_softmax(logits_enc, dim=1).mean(dim=1).mean()  # CE tới phân phối đều (hằng số log 6 khi đạt)
    return l_tone, l_conf - math.log(N_TONES)


# ----------------------------------------------------------------------------- colour (skin-tone) shift
def _srgb_to_linear(c):
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]])
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    lin = _srgb_to_linear(rgb.clamp(0, 1))
    xyz = torch.einsum("ij,bjhw->bihw", _M.to(rgb), lin) / _WHITE.to(rgb).view(1, 3, 1, 1)
    eps = 216 / 24389
    f = torch.where(xyz > eps, xyz.clamp_min(1e-8) ** (1 / 3), (24389 / 27 * xyz + 16) / 116)
    L = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return torch.stack([L, a, b], 1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200
    eps = 6 / 29

    def inv(t):
        return torch.where(t > eps, t ** 3, 3 * eps ** 2 * (t - 4 / 29))

    xyz = torch.stack([inv(fx), inv(fy), inv(fz)], 1) * _WHITE.to(lab).view(1, 3, 1, 1)
    lin = torch.einsum("ij,bjhw->bihw", torch.linalg.inv(_M).to(lab), xyz)
    return _linear_to_srgb(lin.clamp(0, 1)).clamp(0, 1)


def skin_tone_shift(x_norm: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Đổi tông màu da của ảnh đã chuẩn hoá ImageNet. Mỗi ảnh một hệ số t ~ U(-1, 0.5):
    t < 0 → tối hơn, đỏ / vàng hơn (về phía tông V–VI): ΔL = 40·t, Δa = −4·t, Δb = −10·t;
    t > 0 → sáng hơn: ΔL = 20·t, Δb = −6·t (đơn vị CIE-Lab), nhân thêm `strength`.
    Da sáng (ITA ≈ 63°) ở t = −1 về ITA ≈ −22° (vùng tông V)."""
    with torch.autocast(device_type=x_norm.device.type, enabled=False):
        x = x_norm.float() * IMAGENET_STD.to(x_norm) + IMAGENET_MEAN.to(x_norm)
        lab = rgb_to_lab(x)
        t = (torch.rand(x.size(0), 1, 1, device=x.device) * 1.5 - 1.0) * strength
        dark = (t < 0).float()
        dL = t * (40 * dark + 20 * (1 - dark))
        da = -4 * t * dark
        db = -t * (10 * dark + 6 * (1 - dark))
        lab = torch.stack([lab[:, 0] + dL, lab[:, 1] + da, lab[:, 2] + db], 1)
        out = (lab_to_rgb(lab) - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x)
    return out.to(x_norm.dtype)


# ----------------------------------------------------------------------------- one training step
def exp_loss(model: ExpModel, x, y_coarse, y_fine, fst, target, criterion, cfg) -> tuple[torch.Tensor, dict]:
    """Tổng loss cho một micro-batch. `target` = nhãn đưa vào criterion (đã qua mixup nếu có;
    là nhãn chi tiết khi fine_labels)."""
    e = exp_cfg(cfg)
    logits, f = model.forward_train(x)
    loss = criterion(logits, target)
    logs = {"loss_cls": float(loss.detach())}

    if e["fine_labels"] and e["coarse_weight"] > 0:
        coarse_t = target @ model.agg if target.ndim == 2 else F.one_hot(y_coarse, model.agg.size(1)).float()
        l_coarse = -(coarse_t * model.coarse_logits(logits)).sum(1).mean()
        loss = loss + e["coarse_weight"] * l_coarse
        logs["loss_coarse"] = float(l_coarse.detach())

    if e["tone_confusion"] > 0:
        l_tone, l_conf = tone_losses(model, f, fst)
        loss = loss + e["tone_ce"] * l_tone + e["tone_confusion"] * l_conf
        logs.update(loss_tone=float(l_tone.detach()), loss_conf=float(l_conf.detach()))

    if e["supcon"] > 0:
        with torch.autocast(device_type=f.device.type, enabled=False):
            z = model.proj_head(f.float())
        l_sc = supcon_loss(z, y_coarse, e["supcon_temp"])
        loss = loss + e["supcon"] * l_sc
        logs["loss_supcon"] = float(l_sc.detach())

    if e["color_consistency"] > 0:
        x2 = skin_tone_shift(x, e["color_strength"])
        logits2, f2 = model.forward_train(x2)
        l_cons = (1 - F.cosine_similarity(f.float(), f2.float(), dim=1)).mean()
        l_cls2 = criterion(logits2, target)
        loss = loss + e["color_consistency"] * l_cons + e["color_cls"] * l_cls2
        logs.update(loss_cons=float(l_cons.detach()), loss_cls_shift=float(l_cls2.detach()))
    return loss, logs
