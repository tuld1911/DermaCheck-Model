#!/usr/bin/env python3
"""Đánh giá checkpoint trên tập test (hoặc split bất kỳ) + classification report.

  python scripts/evaluate.py --config configs/fitz3_convnext_tiny.yaml \
      --ckpt runs/fitz3_convnext_tiny/best.pt --split test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinclf.config import Config
from skinclf.data import SkinDataset, build_transforms
from skinclf.engine import evaluate
from skinclf.metrics import full_report, report_text
from skinclf.model import create_model
from skinclf.utils import get_device, load_json, save_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    device = get_device()
    class_names = load_json(cfg.data["classes_json"])["classes"]
    num_classes = len(class_names)

    ds = SkinDataset(
        Path(cfg.data["splits_dir"]) / f"{args.split}.csv",
        build_transforms(cfg.data["img_size"], train=False),
    )
    loader = DataLoader(ds, batch_size=cfg.train["batch_size"], shuffle=False,
                        num_workers=cfg.data["num_workers"], pin_memory=True)

    model = create_model(cfg, num_classes).to(device)
    if cfg.train.get("channels_last"):
        model = model.to(memory_format=torch.channels_last)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])

    metrics, y_true, y_pred = evaluate(
        model, loader, device, tta_enabled=not args.no_tta,
        channels_last=bool(cfg.train.get("channels_last")),
    )
    print(f"===== {args.split.upper()} =====")
    print({k: round(v, 4) for k, v in metrics.items()})
    print(report_text(y_true, y_pred, class_names))

    out = args.ckpt.parent / f"eval_{args.split}.json"
    save_json(full_report(y_true, y_pred, class_names), out)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
