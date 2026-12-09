#!/usr/bin/env python3
"""WiSE-FT (Wortsman et al., CVPR 2022): nội suy trọng số backbone giữa bản pretrained và bản đã fine-tune,
θ(α) = (1 − α)·θ_pretrained + α·θ_finetuned; lớp phân loại giữ của bản fine-tune (pretrained không có lớp da liễu).

Không train. α chọn CHỈ trên val Fitz-C (macro-F1, không TTA); α = 0,5 là giá trị mặc định của bài báo, lưu sẵn.
    python scripts/wise_ft.py --run runs/fitz3_convnext_tiny
→ runs/<run>_wise050/best.pt, runs/<run>_wiseval/best.pt (nếu α theo val khác 0,5 và 1) + runs/<run>_wise.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import timm
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinclf.data import SkinDataset, build_transforms  # noqa: E402
from skinclf.engine import evaluate  # noqa: E402
from skinclf.experiments import ExpModel  # noqa: E402
from skinclf.utils import get_device  # noqa: E402

ALPHAS = [0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--val", type=Path, default=ROOT / "data/splits_fitz3/val.csv")
    a = ap.parse_args()
    device = get_device()
    ckpt = torch.load(a.run / "best.pt", map_location="cpu", weights_only=False)
    fine = ckpt.get("fine_to_coarse")
    n_head = len(fine) if fine else len(ckpt["classes"])
    pre = timm.create_model(ckpt["model_name"], pretrained=True, num_classes=n_head).state_dict()
    net = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=n_head)
    head_params = {id(p) for p in net.get_classifier().parameters()}
    head_keys = {n for n, p in net.named_parameters() if id(p) in head_params}
    ft = ckpt["model"]
    dl = DataLoader(SkinDataset(a.val, build_transforms(ckpt["img_size"], train=False)),
                    batch_size=48, shuffle=False, num_workers=4, pin_memory=True)

    def mix(alpha):
        return {k: (v if (k in head_keys or not v.is_floating_point())
                    else (1 - alpha) * pre[k].float() + alpha * v.float()).to(v.dtype) for k, v in ft.items()}

    scores = {}
    for alpha in ALPHAS:
        net.load_state_dict(mix(alpha))
        m = ExpModel(net, fine, len(ckpt["classes"])) if fine else net
        m = m.to(device).to(memory_format=torch.channels_last).eval()
        met, _, _ = evaluate(m, dl, device, tta_enabled=False, channels_last=True)
        scores[alpha] = met["macro_f1"]
        print(f"α={alpha:.2f}  val macro-F1 {met['macro_f1']:.4f}  acc {met['accuracy']:.4f}")
        net.to("cpu")
    best = max(scores, key=scores.get)
    keep = {"wise050": 0.5}
    if best not in (0.5, 1.0):
        keep["wiseval"] = best
    for tag, alpha in keep.items():
        out = Path(str(a.run) + f"_{tag}")
        out.mkdir(parents=True, exist_ok=True)
        torch.save({**{k: v for k, v in ckpt.items() if k != "model"}, "model": mix(alpha), "wise_alpha": alpha},
                   out / "best.pt")
        print("→", out, "α =", alpha)
    Path(str(a.run) + "_wise.json").write_text(json.dumps(
        {"val_macro_f1_by_alpha": scores, "alpha_val_best": best, "saved": keep}, indent=2))


if __name__ == "__main__":
    main()
