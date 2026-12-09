#!/usr/bin/env python3
"""Xử lý mất cân bằng trên KHÔNG GIAN ĐẶC TRƯNG (decoupling / cRT, Kang et al. ICLR 2020).

SMOTE / ADASYN không áp lên pixel ảnh (xem tài liệu hướng dẫn, mục 4), nên: đóng băng backbone đã train,
trích vector đặc trưng 768 chiều (trung bình 3 view TTA), rồi train lại lớp phân loại (Logistic Regression)
với từng phương pháp cân bằng của imbalanced-learn — đúng quy trình trong tài liệu:
  - resampling CHỈ trên training fold (imblearn Pipeline), val / test / DDI / PAD giữ phân bố gốc;
  - so sánh bằng Stratified 5-fold CV trên tập train (macro-F1, AP ác tính), KHÔNG chọn bằng test / DDI;
  - đánh giá cuối một lần trên test nguyên bản.

    python scripts/imbalance_posthoc.py --run runs/fitz3i_none_s42 --tag none_s42
→ reports/results_imb/preds/crt_<tag>_<head>__{val,indomain,ddi,pad}.csv + reports/results_imb/crt_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_external as ev  # noqa: E402
from skinclf.data import SkinDataset, build_transforms  # noqa: E402
from skinclf.utils import get_device  # noqa: E402

CLASSES = ["benign", "malignant", "non-neoplastic"]
SPLITS = {"train": "data/splits_fitz3/train.csv", "val": "data/splits_fitz3/val.csv",
          "indomain": "data/splits_fitz3/test.csv", "ddi": "data/external/ddi.csv", "pad": "data/external/pad.csv"}


@torch.no_grad()
def extract(run: Path, device, bs: int, workers: int) -> dict[str, np.ndarray]:
    cache = run / "features_tta.npz"
    if cache.exists():
        return dict(np.load(cache))
    model, _, img_size = ev.load_run(run, device)
    out = {}
    for name, csv in SPLITS.items():
        ds = SkinDataset(ROOT / csv, build_transforms(img_size, train=False))
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
        feats = []
        for x, _ in dl:
            x = x.to(device).to(memory_format=torch.channels_last)
            f = sum(model.forward_head(model.forward_features(v), pre_logits=True).float()
                    for v in (x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]))) / 3
            feats.append(f.cpu().numpy())
        out[name] = np.concatenate(feats)
        print(f"  features {name}: {out[name].shape}")
    np.savez_compressed(cache, **out)
    return out


def heads(y: np.ndarray) -> dict:
    """Các phương pháp trong tài liệu (mục 4–5). Tỉ lệ = số mẫu mỗi lớp thiểu số / số mẫu lớp đa số."""
    from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
    from imblearn.pipeline import Pipeline
    from imblearn.under_sampling import RandomUnderSampler

    counts = np.bincount(y)
    major = int(counts.argmax())

    def ratio(r):
        return {c: max(int(n), int(r * counts[major])) for c, n in enumerate(counts) if c != major}

    def pipe(sampler=None, cw=None):
        steps = [("scaler", StandardScaler())]
        if sampler is not None:
            steps.append(("sampler", sampler))
        steps.append(("model", LogisticRegression(max_iter=5000, C=1.0, class_weight=cw)))
        return Pipeline(steps)

    return {
        "baseline": pipe(),
        "class_weight": pipe(cw="balanced"),
        "ros_1_1": pipe(RandomOverSampler(random_state=42)),
        "rus_1_1": pipe(RandomUnderSampler(random_state=42)),
        "smote_1_3": pipe(SMOTE(sampling_strategy=ratio(1 / 3), random_state=42)),
        "smote_1_2": pipe(SMOTE(sampling_strategy=ratio(1 / 2), random_state=42)),
        "smote_1_1": pipe(SMOTE(sampling_strategy=ratio(1.0), random_state=42)),
        "adasyn_1_1": pipe(ADASYN(sampling_strategy=ratio(1.0), random_state=42)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/results_imb")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    device = get_device()
    F = extract(a.run, device, a.batch_size, a.workers)
    dfs = {k: pd.read_csv(ROOT / v, keep_default_na=False) for k, v in SPLITS.items()}
    y_tr = dfs["train"]["label"].to_numpy(int)
    y_va = dfs["val"]["label"].to_numpy(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"macro_f1": "f1_macro",
               "ap_malignant": lambda est, X, y: average_precision_score(y == 1, est.predict_proba(X)[:, 1])}
    res = {"run": a.run.name, "train_counts": np.bincount(y_tr).tolist(), "heads": {}}
    for name, est in heads(y_tr).items():
        s = cross_validate(est, F["train"], y_tr, cv=cv, scoring=scoring, n_jobs=5)
        est.fit(F["train"], y_tr)
        p_va = est.predict_proba(F["val"])
        r = {"cv_macro_f1": float(s["test_macro_f1"].mean()), "cv_macro_f1_std": float(s["test_macro_f1"].std()),
             "cv_ap_malignant": float(s["test_ap_malignant"].mean()),
             "val_macro_f1": float(f1_score(y_va, p_va.argmax(1), average="macro")),
             "val_accuracy": float((p_va.argmax(1) == y_va).mean())}
        res["heads"][name] = r
        print(f"[{name:12s}] CV mF1 {r['cv_macro_f1']:.4f}±{r['cv_macro_f1_std']:.4f} AP {r['cv_ap_malignant']:.4f} "
              f"| val mF1 {r['val_macro_f1']:.4f} acc {r['val_accuracy']:.4f}")
        for split in ("val", "indomain", "ddi", "pad"):
            ev.save_preds(a.out / "preds" / f"crt_{a.tag}_{name}__{split}.csv", dfs[split],
                          est.predict_proba(F[split]), CLASSES)
    res["cv_best"] = max(res["heads"], key=lambda k: res["heads"][k]["cv_macro_f1"])
    res["val_best"] = max(res["heads"], key=lambda k: res["heads"][k]["val_macro_f1"])
    print("chọn theo CV:", res["cv_best"], "| theo val:", res["val_best"])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"crt_{a.tag}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
