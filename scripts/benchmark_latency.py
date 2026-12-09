#!/usr/bin/env python3
"""Đo thời gian suy luận 1 ảnh (batch 1) của các model — cho bảng chi phí tính toán trong luận văn.

  python scripts/benchmark_latency.py --runs runs/fitz3_effnet_b0 runs/fitz3_convnext_tiny --out reports/results_fitz3/latency.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import timm
import torch
import torch.nn.functional as F


def bench(model, x, tta: bool, device, n: int = 60, warmup: int = 10) -> float:
    views = (lambda t: [t, torch.flip(t, dims=[3]), torch.flip(t, dims=[2])]) if tta else (lambda t: [t])
    times = []
    with torch.no_grad():
        for i in range(n + warmup):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            p = sum(F.softmax(model(v), 1) for v in views(x))
            _ = p.cpu()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("reports/results_fitz3/latency.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    res = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), "runs": {}}
    for run in args.runs:
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        m = timm.create_model(ck["model_name"], pretrained=False, num_classes=len(ck["classes"]))
        m.load_state_dict(ck["model"]); m.eval().to(device)
        s = int(ck["img_size"])
        x = torch.randn(1, 3, s, s, device=device)
        res["runs"][run.name] = {
            "params_m": round(sum(p.numel() for p in m.parameters()) / 1e6, 1), "img_size": s,
            "ms_single": round(bench(m, x, False, device), 2), "ms_tta": round(bench(m, x, True, device), 2),
        }
        print(run.name, res["runs"][run.name])
        del m; torch.cuda.empty_cache() if device.type == "cuda" else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print("→", args.out)


if __name__ == "__main__":
    main()
