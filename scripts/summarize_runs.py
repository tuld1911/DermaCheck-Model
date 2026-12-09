"""Tổng hợp siêu tham số + quá trình train của mọi run từ runs/<run>/ (không cần PC / GPU).

Đọc config_snapshot.json, run_meta.json, train_log.csv, test_report.json (và best.pt nếu có) →
reports/training_runs.md.

    python scripts/summarize_runs.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "reports/training_runs.md"

GROUPS = [
    ("Fitzpatrick17k-C, lấy mẫu cân bằng lớp (chọn theo macro-F1)", "fitz3_"),
    ("Fitzpatrick17k-C, lấy mẫu tự nhiên (chọn theo accuracy)", "fitz3n_"),
    ("Thí nghiệm tổng quát hoá — ConvNeXt-Tiny, DDI chỉ để test (reports/results_exp/comparison.md)", "fitz3x_"),
]
SAMPLER = {"balanced": "cân bằng lớp", "none": "tự nhiên"}


def load(run: Path) -> dict:
    cfg = json.loads((run / "config_snapshot.json").read_text())
    rows = list(csv.DictReader(open(run / "train_log.csv")))
    test = json.loads((run / "test_report.json").read_text())
    meta = json.loads((run / "run_meta.json").read_text()) if (run / "run_meta.json").exists() else {}
    sel = cfg.get("train", {}).get("select_metric", "macro_f1")
    col = "val_acc" if sel == "accuracy" else "val_macro_f1"
    best_row = max(rows, key=lambda r: float(r[col]))  # cùng tiêu chí train.py dùng để giữ checkpoint
    best_epoch, best_val = int(best_row["epoch"]), float(best_row[col])
    if (run / "best.pt").exists():  # nếu có checkpoint → lấy đúng epoch đã lưu
        try:
            import torch
            ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
            best_epoch = int(ck.get("epoch", best_epoch))
            best_val = float(ck.get("val_accuracy" if sel == "accuracy" else "val_macro_f1", best_val))
        except Exception:  # noqa: BLE001 — thiếu torch hay checkpoint lỗi thì dùng train_log
            pass
    return dict(name=run.name, cfg=cfg, rows=rows, test=test, meta=meta, sel=sel,
                best_epoch=best_epoch, best_val=best_val)


def phases(cfg: dict) -> str:
    return " → ".join(f"{p['unfreeze']} {p['epochs']}ep @ {p['lr']:g}" for p in cfg.get("phases", []))


def main() -> None:
    runs = {p.name: load(p) for p in sorted(RUNS.iterdir()) if (p / "config_snapshot.json").exists()}
    L = ["# Tổng hợp các lần huấn luyện", "",
         "Sinh tự động từ `runs/<run>/` bởi `scripts/summarize_runs.py` — không cần PC.", ""]

    ref = runs.get("fitz3_convnext_tiny")
    if ref:
        c, m = ref["cfg"], ref["meta"].get("env", {})
        L += ["## Siêu tham số chung (recipe giống nhau cho mọi run chính)", "",
              "| Nhóm | Giá trị |", "|---|---|",
              f"| Seed | {c['seed']} |",
              f"| Fine-tune 3 pha | {phases(c)} (warm-up {', '.join(str(p['warmup']) for p in c['phases'])} epoch) |",
              f"| Optimizer | AdamW, weight decay {c['optim']['weight_decay']}, betas {tuple(c['optim']['betas'])}; cosine + warm-up |",
              f"| Batch | {c['train']['batch_size']} × tích luỹ {c['train']['grad_accum']} = {c['train']['batch_size'] * c['train']['grad_accum']} (ResNet-50: xem bảng) |",
              f"| Mixed precision / channels-last / clip grad | {c['train']['amp']} / {c['train']['channels_last']} / {c['train']['clip_grad_norm']} |",
              f"| Dừng sớm | sau {c['train']['early_stop_patience']} epoch không cải thiện |",
              f"| Loss | {c['loss']['type']} (γ = {c['loss']['gamma']}, label smoothing {c['loss']['label_smoothing']}, trọng số lớp: {c['loss']['class_weight']}) |",
              f"| Mixup / CutMix | α = {c['mixup']['mixup_alpha']} / {c['mixup']['cutmix_alpha']}, xác suất {c['mixup']['prob']}, tỉ lệ chuyển {c['mixup']['switch_prob']} |",
              f"| Regularisation | dropout {c['model']['drop_rate']}, drop-path {c['model']['drop_path_rate']} (theo từng model, xem bảng) |",
              f"| TTA khi test | {'gốc + lật ngang + lật dọc' if c['tta']['enabled'] else 'không'} |",
              f"| EMA | {'bật' if c['train']['ema'] else 'tắt'} |",
              f"| Môi trường | torch {m.get('torch', '?')}, timm {m.get('timm', '?')}, {m.get('gpu', '?')} ({m.get('vram_gb', '?')} GB) |", ""]

    for title, key in GROUPS:
        sel_runs = [r for n, r in runs.items() if (n.startswith(key) if not key.startswith("_") else n.endswith(key))]
        if key == "fitz3_":
            sel_runs = [r for r in sel_runs if not r["name"].startswith("fitz3n_")]
        if not sel_runs:
            continue
        L += [f"## {title}", "",
              "| Run | Model (timm) | Ảnh | Lấy mẫu | Batch | Dropout / drop-path | Epoch chạy | Epoch tốt nhất | Val (tiêu chí) | Test acc | Test macro-F1 | Thời gian |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sel_runs:
            c, rows, t = r["cfg"], r["rows"], r["test"]
            L.append(
                f"| `{r['name']}` | {c['model']['name']} | {c['data']['img_size']} | "
                f"{SAMPLER.get(c['data'].get('sampler', 'balanced'), c['data'].get('sampler'))} | "
                f"{c['train']['batch_size']}×{c['train']['grad_accum']} | {c['model']['drop_rate']} / {c['model'].get('drop_path_rate', 0)} | "
                f"{len(rows)} | {r['best_epoch']} | {r['best_val']:.4f} ({'acc' if r['sel'] == 'accuracy' else 'macro-F1'}) | "
                f"{t['accuracy']:.4f} | {t['macro_f1']:.4f} | {float(rows[-1]['elapsed_min']):.1f} phút |")
        L.append("")

    L += ["## Ghi chú", "",
          "- `Epoch tốt nhất` lấy từ `best.pt` nếu có trên máy; nếu không, lấy epoch có chỉ số validation cao nhất trong "
          "`train_log.csv` theo đúng tiêu chí chọn checkpoint của run đó.",
          "- Đường cong train từng epoch (loss, learning rate, chỉ số validation) nằm ở `runs/<run>/train_log.csv`; "
          "kết quả test chi tiết (precision / recall / F1 từng lớp, confusion matrix) ở `runs/<run>/test_report.json`.",
          "- `Thời gian` = thời điểm kết thúc epoch cuối trong `train_log.csv`, **chưa gồm bước test cuối có TTA** — "
          "nên ngắn hơn thời gian tổng ghi trong luận văn khoảng 0,1–0,4 phút.",
          "- Gói mã nguồn chỉ kèm `best.pt` của model production (`runs/fitz3_convnext_tiny`); các run khác có log, config và kết quả — train lại bằng `scripts/train.py`.", ""]
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
