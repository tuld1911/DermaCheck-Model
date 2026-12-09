#!/usr/bin/env python3
"""Lưu xác suất (có TTA) của nhiều run trên một split bất kỳ — dùng để chọn ngưỡng / trọng số trên VAL.

    python scripts/predict_split.py --runs runs/fitz3_convnext_tiny ... --csv data/splits_fitz3/val.csv --tag val \
        --out reports/results_imb
→ <out>/preds/<run>__<tag>.csv (cùng định dạng evaluate_external.py). Không tính chỉ số, không chọn gì.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_external as ev  # noqa: E402
from skinclf.utils import get_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--csv", type=Path, default=Path("data/splits_fitz3/val.csv"))
    ap.add_argument("--tag", default="val")
    ap.add_argument("--out", type=Path, default=Path("reports/results_imb"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    device = get_device()
    df = pd.read_csv(a.csv, keep_default_na=False)
    for run in a.runs:
        dst = a.out / "preds" / f"{run.name}__{a.tag}.csv"
        if dst.exists():
            print("skip", dst)
            continue
        model, classes, img_size = ev.load_run(run, device)
        probs = ev.infer(model, a.csv, img_size, device, a.batch_size, a.workers)
        ev.save_preds(dst, df, probs, classes)
        print(f"✓ {dst}  acc {(probs.argmax(1) == df['label'].to_numpy()).mean():.4f}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
