"""Trích đặc trưng ảnh bằng foundation model (đóng băng) cho Fitzpatrick17k-C + DDI + PAD → linear probe.

Mỗi ảnh lấy 3 view (gốc, lật ngang, lật dọc) như TTA. Lưu features/<model>/<tập>.npz gồm
  feats [N, 3, D] (float16) và path [N]. DDI / PAD chỉ được trích để TEST — linear probe chỉ học trên Fitz-C train.

Backend (chọn bằng --model):
  dinov2_b / dinov2_l  DINOv2 ViT-B/14, ViT-L/14 (timm, ảnh tự nhiên LVD-142M) — mốc foundation model tổng quát
  monet                MONET, CLIP ViT-L/14 học trên 105.550 cặp ảnh–văn bản da liễu (Hugging Face suinleelab/monet)
  panderm_l / panderm_b PanDerm ViT-L/16, ViT-B/16 (Nature Medicine 2025) — cần repo PanDerm (PANDERM_REPO) và checkpoint
                       (PANDERM_CKPT), tải thủ công từ Google Drive theo README của repo (CC-BY-NC-ND 4.0)

    python scripts/foundation_features.py --model dinov2_b
    PANDERM_REPO=~/PanDerm PANDERM_CKPT=~/weights/panderm_ll_data6_checkpoint-499.pth python scripts/foundation_features.py --model panderm_l
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
SETS = {"train": "data/splits_fitz3/train.csv", "val": "data/splits_fitz3/val.csv", "test": "data/splits_fitz3/test.csv",
        "ddi": "data/external/ddi.csv", "pad": "data/external/pad.csv"}
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


class Images(Dataset):
    def __init__(self, csv: Path, tf):
        self.df = pd.read_csv(csv, keep_default_na=False)
        self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.tf(Image.open(self.df["path"].iloc[i]).convert("RGB"))


def eval_tf(size: int, norm, resize: int | None = None):
    return transforms.Compose([transforms.Resize(resize or int(round(size / 0.875))), transforms.CenterCrop(size),
                               transforms.ToTensor(), transforms.Normalize(*norm)])


# ------------------------------------------------------------------ backends: trả (encode(x)->[B,D], transform)
def load_dinov2(size: str):
    import timm
    name = {"b": "vit_base_patch14_dinov2.lvd142m", "l": "vit_large_patch14_dinov2.lvd142m"}[size]
    m = timm.create_model(name, pretrained=True, num_classes=0, img_size=224)
    return m, (lambda x: m(x)), eval_tf(224, IMAGENET)


def load_monet():
    from transformers import CLIPModel
    m = CLIPModel.from_pretrained("suinleelab/monet")

    def encode(x):
        out = m.get_image_features(pixel_values=x)  # transformers ≥ 5: object có pooler_output (đã chiếu, 768 chiều)
        return out if torch.is_tensor(out) else out.pooler_output

    return m, encode, eval_tf(224, CLIP, resize=224)


def load_panderm(size: str):
    repo, ckpt = os.environ.get("PANDERM_REPO"), os.environ.get("PANDERM_CKPT")
    if not repo or not ckpt:
        sys.exit("Đặt PANDERM_REPO (repo PanDerm đã clone) và PANDERM_CKPT (file .pth tải từ README của repo).")
    sys.path.insert(0, str(Path(repo).expanduser() / "classification"))
    from models.modeling_finetune import panderm_base_patch16_224, panderm_large_patch16_224  # noqa: E402
    m = panderm_large_patch16_224() if size == "l" else panderm_base_patch16_224()
    sd = torch.load(Path(ckpt).expanduser(), map_location="cpu", weights_only=True)
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    sd = {k.replace("encoder.", ""): v for k, v in sd.items()}  # giống classification/models/builder.py
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(f"[panderm] thiếu {len(missing)} khoá, thừa {len(unexpected)} khoá (head bị bỏ nên vài khoá head thiếu là bình thường)")
    m.head = torch.nn.Identity()
    return m, (lambda x: m(x)), transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                                    transforms.ToTensor(),
                                                    transforms.Normalize((0.485, 0.456, 0.406), (0.228, 0.224, 0.225))])


BACKENDS = {"dinov2_b": lambda: load_dinov2("b"), "dinov2_l": lambda: load_dinov2("l"), "monet": load_monet,
            "panderm_l": lambda: load_panderm("l"), "panderm_b": lambda: load_panderm("b")}


@torch.no_grad()
def extract_torch(model_name: str, sets: list[str], out: Path, bs: int, workers: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model, encode, tf = BACKENDS[model_name]()
    model.to(device).eval()
    for s in sets:
        ds = Images(ROOT / SETS[s], tf)
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
        chunks = []
        for x in dl:
            x = x.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                views = [encode(x), encode(torch.flip(x, dims=[3])), encode(torch.flip(x, dims=[2]))]
            chunks.append(torch.stack([v.float() for v in views], 1).cpu().numpy().astype(np.float16))
        feats = np.concatenate(chunks)
        np.savez_compressed(out / f"{s}.npz", feats=feats, path=ds.df["path"].to_numpy())
        print(f"  {s}: {feats.shape}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(BACKENDS))
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = ROOT / "features" / a.model
    out.mkdir(parents=True, exist_ok=True)
    print(f"[features] {a.model} → {out}")
    extract_torch(a.model, a.sets, out, a.batch_size, a.workers)


if __name__ == "__main__":
    main()
