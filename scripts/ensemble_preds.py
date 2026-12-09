"""Ensemble sau dự đoán: trung bình xác suất 3 nhóm của nhiều run đã đánh giá (CNN, soup, linear probe foundation model).

Thành phần của mỗi ensemble phải được CỐ ĐỊNH TRƯỚC (hoặc chọn theo val Fitz-C) — không chọn theo DDI / PAD.
Đọc preds/<run>__{indomain,ddi,pad}.csv trong reports/results_exp hoặc reports/results_fitz3; ghi ens_<tên>.json
+ preds cùng định dạng evaluate_external.py → scripts/compare_experiments.py đưa vào bảng chung.

    python scripts/ensemble_preds.py --name fine_arch --runs soupfine6_uniform fitz3x_fine_b0 fitz3x_fine_v2s fitz3x_fine_r50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_external as ev  # noqa: E402

CLASSES = ["benign", "malignant", "non-neoplastic"]
PCOLS = [f"p_{c}" for c in CLASSES]
DIRS = [ROOT / "reports/results_exp/preds", ROOT / "reports/results_fitz3/preds"]


def load(run: str, ds: str) -> pd.DataFrame:
    for d in DIRS:
        p = d / f"{run}__{ds}.csv"
        if p.exists():
            return pd.read_csv(p, keep_default_na=False)
    raise FileNotFoundError(f"không thấy dự đoán {run}__{ds}.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/results_exp")
    a = ap.parse_args()
    run = f"ens_{a.name}"
    res = {"run": run, "members": a.runs, "external": {}}
    for ds in ("indomain", "ddi", "pad"):
        dfs = [load(r, ds) for r in a.runs]
        for d in dfs[1:]:
            assert (d["path"].to_numpy() == dfs[0]["path"].to_numpy()).all(), f"{ds}: thứ tự ảnh khác nhau"
        base = dfs[0].drop(columns=PCOLS + ["pred"])
        p = np.mean([d[PCOLS].to_numpy(dtype=float) for d in dfs], axis=0)
        ev.save_preds(a.out / "preds" / f"{run}__{ds}.csv", base, p, CLASSES)
        if ds == "indomain":
            y, pred = base["label"].to_numpy(), p.argmax(1)
            known = (base["fst"] > 0).to_numpy()
            res["indomain"] = {
                "accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
                "weighted_f1": float(f1_score(y, pred, average="weighted")),
                "confusion_matrix": confusion_matrix(y, pred).tolist(),
                "malignant_auroc": ev.safe_auc((y == 1).astype(int), p[:, 1]),
                "malignant_sensitivity": float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)),
                "fairness": ev.fairness_multiclass(y[known], pred[known], base["fst"].to_numpy()[known], 3)}
        else:
            yb, pm, pb = base["label"].astype(int).to_numpy(), p[:, 1], (p.argmax(1) == 1).astype(int)
            res["external"][ds] = {"overall": ev.binary_block(yb, pm, pb), **ev.tone_breakdown(base, pm, pb)}
    (a.out / f"{run}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    i = res["indomain"]
    print(f"[{run}] {len(a.runs)} thành viên · Fitz acc {i['accuracy']:.3f} mF1 {i['macro_f1']:.3f} "
          f"AUROC {i['malignant_auroc']:.3f} | DDI AUROC {res['external']['ddi']['overall']['auroc']:.3f} | "
          f"PAD AUROC {res['external']['pad']['overall']['auroc']:.3f}")


if __name__ == "__main__":
    main()
