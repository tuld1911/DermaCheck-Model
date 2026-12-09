#!/usr/bin/env python3
"""Đánh giá đầy đủ cho luận văn: in-domain (3 lớp) + công bằng theo tông da + kiểm tra ngoài.

Với mỗi run (thư mục có best.pt):
  A) In-domain — test Fitzpatrick17k-C, 3 lớp: accuracy, macro-F1, AUROC(ác tính),
     accuracy theo tông da FST 1–6, PQD / DPM / EOM (FairDisCo) và NAR (CIRCLe).
  B) External — DDI, PAD-UFES-20 (sinh thiết), nhị phân ác/lành với P(ác) = p[:, malignant]:
     AUROC, accuracy, độ nhạy, độ đặc hiệu, balanced accuracy — tổng và theo nhóm tông da.

  python scripts/evaluate_external.py --runs runs/fitz3_convnext_tiny runs/fitz3_resnet50 \
      --indomain data/splits_fitz3/test.csv --external data/external/ddi.csv data/external/pad.csv \
      --out reports/results_fitz3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinclf.data import SkinDataset, build_transforms  # noqa: E402
from skinclf.engine import predict_probs  # noqa: E402
from skinclf.utils import get_device  # noqa: E402


# ----------------------------------------------------------------- metric helpers
MIN_GROUP = 30  # nhóm tông da nhỏ hơn → vẫn báo cáo nhưng không tính vào chênh lệch
def safe_auc(y: np.ndarray, s: np.ndarray) -> float | None:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None


def binary_block(y: np.ndarray, p_mal: np.ndarray, pred: np.ndarray) -> dict:
    """Các chỉ số nhị phân; pred = quyết định của model (argmax 3 lớp == malignant)."""
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {
        "n": int(len(y)), "n_malignant": int(y.sum()),
        "auroc": safe_auc(y, p_mal),
        "accuracy": float(accuracy_score(y, pred)),
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "balanced_acc": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else None,
    }


def fairness_multiclass(y: np.ndarray, pred: np.ndarray, groups: np.ndarray, n_cls: int) -> dict:
    """PQD, DPM, EOM (Du et al. 2022) + NAR (Pakzad et al. 2022) trên các nhóm tông da.

    PQD = min acc / max acc. DPM = TB_lớp[min_j P(ŷ=i|s=j) / max_j ...].
    EOM = TB_lớp[min_j P(ŷ=i|y=i,s=j) / max_j ...]. NAR = (max acc − min acc) / mean acc.
    Nhóm thiếu mẫu của một lớp được bỏ qua ở lớp đó (không định nghĩa được recall).
    """
    gs = sorted(np.unique(groups))
    acc = {int(g): float(accuracy_score(y[groups == g], pred[groups == g])) for g in gs}
    accs = np.array(list(acc.values()))
    dpm, eom = [], []
    for i in range(n_cls):
        pos_rate = [np.mean(pred[groups == g] == i) for g in gs]
        if max(pos_rate) > 0:
            dpm.append(min(pos_rate) / max(pos_rate))
        tpr = [np.mean(pred[(groups == g) & (y == i)] == i)
               for g in gs if ((groups == g) & (y == i)).sum() > 0]
        if len(tpr) >= 2 and max(tpr) > 0:
            eom.append(min(tpr) / max(tpr))
    return {
        "acc_by_fst": acc,
        "n_by_fst": {int(g): int((groups == g).sum()) for g in gs},
        "PQD": float(accs.min() / accs.max()),
        "DPM": float(np.mean(dpm)) if dpm else None,
        "EOM": float(np.mean(eom)) if eom else None,
        "NAR": float((accs.max() - accs.min()) / accs.mean()),
    }


def tone_breakdown(df: pd.DataFrame, p_mal: np.ndarray, pred: np.ndarray) -> dict:
    out = {}
    for tone in sorted(t for t in df["tone"].astype(str).unique() if t not in ("", "nan")):
        m = (df["tone"].astype(str) == tone).to_numpy()
        out[tone] = binary_block(df["label"].to_numpy()[m], p_mal[m], pred[m])
    # Chênh lệch chỉ tính trên nhóm đủ lớn (≥ MIN_GROUP ảnh) — vd PAD chỉ có 11 ảnh tông V–VI
    big = [v for v in out.values() if v["n"] >= MIN_GROUP]
    aucs = [v["auroc"] for v in big if v["auroc"] is not None]
    sens = [v["sensitivity"] for v in big if v["sensitivity"] is not None]
    gap = {"auroc_gap": max(aucs) - min(aucs) if len(aucs) >= 2 else None,
           "sensitivity_gap": max(sens) - min(sens) if len(sens) >= 2 else None,
           "gap_groups": [t for t, v in out.items() if v["n"] >= MIN_GROUP]}
    return {"by_tone": out, **gap}


def save_preds(path: Path, df: pd.DataFrame, probs: np.ndarray, classes: list[str]) -> None:
    """Lưu xác suất từng ảnh (để vẽ ROC, phân tích lỗi, chọn ví dụ Grad-CAM)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for i, c in enumerate(classes):
        out[f"p_{c}"] = probs[:, i]
    out["pred"] = [classes[i] for i in probs.argmax(1)]
    out.to_csv(path, index=False)


# ----------------------------------------------------------------- model / inference
def load_run(run_dir: Path, device):
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    classes = ckpt["classes"]
    fine = ckpt.get("fine_to_coarse")  # thí nghiệm nhãn chi tiết → gộp xác suất về 3 nhóm
    model = timm.create_model(ckpt["model_name"], pretrained=False,
                              num_classes=len(fine) if fine else len(classes))
    model.load_state_dict(ckpt["model"])
    if fine:
        from skinclf.experiments import ExpModel
        model = ExpModel(model, fine, len(classes))
    model.to(device).to(memory_format=torch.channels_last).eval()
    model.color_constancy = ckpt.get("color_constancy")  # tiền xử lý màu phải giống lúc train
    return model, classes, int(ckpt["img_size"])


def infer(model, csv_path: Path, img_size: int, device, bs: int, workers: int):
    ds = SkinDataset(csv_path, build_transforms(img_size, train=False,
                                                color_constancy=getattr(model, "color_constancy", None)))
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
    probs, _ = predict_probs(model, dl, device, tta_enabled=True, channels_last=True)
    return probs


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--indomain", type=Path, default=Path("data/splits_fitz3/test.csv"))
    ap.add_argument("--external", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, default=Path("reports/results_fitz3"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = get_device()

    summary_rows = []
    for run in args.runs:
        model, classes, img_size = load_run(run, device)
        mal = classes.index("malignant")
        res = {"run": run.name, "img_size": img_size}

        # ---- A) in-domain
        ind = pd.read_csv(args.indomain)
        probs = infer(model, args.indomain, img_size, device, args.batch_size, args.workers)
        y, pred = ind["label"].to_numpy(), probs.argmax(1)
        save_preds(args.out / "preds" / f"{run.name}__indomain.csv", ind, probs, classes)
        known = (ind["fst"] > 0).to_numpy()  # fst 0 = không rõ → loại khỏi fairness
        y_bin = (y == mal).astype(int)
        res["indomain"] = {
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "confusion_matrix": confusion_matrix(y, pred).tolist(),
            "malignant_auroc": safe_auc(y_bin, probs[:, mal]),
            "malignant_sensitivity": float(((pred == mal) & (y == mal)).sum() / max((y == mal).sum(), 1)),
            "fairness": fairness_multiclass(y[known], pred[known],
                                            ind["fst"].to_numpy()[known], len(classes)),
        }

        # ---- B) external
        res["external"] = {}
        for ext in args.external:
            if not ext.exists():
                print(f"  ⚠️ bỏ qua {ext} (chưa có)"); continue
            edf = pd.read_csv(ext, keep_default_na=False)
            p = infer(model, ext, img_size, device, args.batch_size, args.workers)
            save_preds(args.out / "preds" / f"{run.name}__{ext.stem}.csv", edf, p, classes)
            p_mal, pred_b = p[:, mal], (p.argmax(1) == mal).astype(int)
            yb = edf["label"].astype(int).to_numpy()
            block = {"overall": binary_block(yb, p_mal, pred_b),
                     **tone_breakdown(edf, p_mal, pred_b)}
            if "biopsied" in edf and not edf["biopsied"].astype(str).eq("True").all():
                m = edf["biopsied"].astype(str).eq("True").to_numpy()
                block["biopsied_only"] = binary_block(yb[m], p_mal[m], pred_b[m])
            res["external"][ext.stem] = block

        (args.out / f"{run.name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        fa = res["indomain"]["fairness"]
        row = {"model": run.name, "acc": res["indomain"]["accuracy"],
               "macro_f1": res["indomain"]["macro_f1"],
               "auroc_mal": res["indomain"]["malignant_auroc"],
               "PQD": fa["PQD"], "DPM": fa["DPM"], "EOM": fa["EOM"], "NAR": fa["NAR"]}
        for name, b in res["external"].items():
            row[f"{name}_auroc"] = b["overall"]["auroc"]
            row[f"{name}_sens"] = b["overall"]["sensitivity"]
            row[f"{name}_auroc_gap"] = b.get("auroc_gap")
        summary_rows.append(row)
        print(f"[{run.name}] " + "  ".join(f"{k}={v:.3f}" for k, v in row.items()
                                           if isinstance(v, float)))
        del model; torch.cuda.empty_cache()

    summ = pd.DataFrame(summary_rows)
    summ.to_csv(args.out / "summary.csv", index=False)
    try:
        md = summ.to_markdown(index=False, floatfmt=".3f")
    except ImportError:  # thiếu tabulate
        md = summ.round(3).to_string(index=False)
    (args.out / "summary.md").write_text(md)
    print(f"\n[done] → {args.out}/summary.md")


if __name__ == "__main__":
    main()
