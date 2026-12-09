"""Linear probe trên đặc trưng foundation model (scripts/foundation_features.py) — DDI / PAD chỉ để test.

- Học: logistic regression (class_weight='balanced', giống lấy mẫu cân bằng của baseline) trên Fitz-C TRAIN,
  dùng cả 3 view (gốc, lật ngang, lật dọc) như augmentation; đặc trưng chuẩn hoá theo mean/std của train.
- Chọn C: theo val macro-F1 của Fitz-C (3 nhóm). Không refit trên val, không nhìn DDI / PAD.
- Dự đoán: trung bình xác suất qua 3 view (giống TTA).
- --fine: học trên 114 bệnh (cột diag) rồi cộng xác suất về 3 nhóm (Esteva).
Xuất reports/results_exp/fm_<model>[_fine].json + preds/*.csv cùng định dạng evaluate_external.py
→ scripts/compare_experiments.py đưa vào bảng chung.

    python scripts/linear_probe.py --model panderm_l [--fine]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import evaluate_external as ev  # noqa: E402
from foundation_features import SETS  # noqa: E402
from skinclf.data import fine_label_map  # noqa: E402

CLASSES = ["benign", "malignant", "non-neoplastic"]


def load(model: str, s: str) -> tuple[np.ndarray, pd.DataFrame]:
    z = np.load(ROOT / "features" / model / f"{s}.npz", allow_pickle=True)
    df = pd.read_csv(ROOT / SETS[s], keep_default_na=False)
    assert (z["path"] == df["path"].to_numpy()).all(), f"{s}: thứ tự ảnh trong features khác CSV"
    return z["feats"].astype(np.float32), df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fine", action="store_true")
    ap.add_argument("--Cs", nargs="+", type=float, default=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    ap.add_argument("--out", type=Path, default=ROOT / "reports/results_exp")
    a = ap.parse_args()
    run = f"fm_{a.model}" + ("_fine" if a.fine else "")

    data = {s: load(a.model, s) for s in SETS}
    Xtr, dtr = data["train"]
    mu, sd = Xtr.reshape(-1, Xtr.shape[-1]).mean(0), Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    norm = {s: (X - mu) / sd for s, (X, _) in data.items()}

    if a.fine:
        fine_classes, f2c = fine_label_map(ROOT / SETS["train"])
        idx = {d: i for i, d in enumerate(fine_classes)}
        ytr = dtr["diag"].map(idx).to_numpy()
        agg = np.zeros((len(fine_classes), 3))
        agg[np.arange(len(fine_classes)), f2c] = 1
    else:
        ytr, agg = dtr["label"].to_numpy(), None
    v = Xtr.shape[1]
    Xfit, yfit = norm["train"].reshape(-1, Xtr.shape[-1]), np.repeat(ytr, v)

    def probs(clf, X):
        p = np.mean([clf.predict_proba(X[:, i]) for i in range(X.shape[1])], axis=0)
        if agg is not None:
            full = np.zeros((len(p), agg.shape[0]))
            full[:, clf.classes_] = p
            p = full @ agg
        return p

    yval = data["val"][1]["label"].to_numpy()
    best, scores = None, {}
    for C in a.Cs:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        clf.fit(Xfit, yfit)
        f1 = f1_score(yval, probs(clf, norm["val"]).argmax(1), average="macro")
        scores[C] = round(float(f1), 4)
        print(f"  C={C:<6} val macro-F1 {f1:.4f}")
        if best is None or f1 > best[1]:
            best = (clf, f1, C)
    clf, f1v, C = best
    print(f"[probe] chọn C={C} (val macro-F1 {f1v:.4f})")

    out = {"run": run, "probe": {"C": C, "val_macro_f1": f1v, "val_by_C": scores, "fine": a.fine,
                                 "dim": int(Xtr.shape[-1])}}
    pd_dir = a.out / "preds"
    # in-domain
    p, dte = probs(clf, norm["test"]), data["test"][1]
    y, pred = dte["label"].to_numpy(), p.argmax(1)
    ev.save_preds(pd_dir / f"{run}__indomain.csv", dte, p, CLASSES)
    known = (dte["fst"] > 0).to_numpy()
    out["indomain"] = {
        "accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "malignant_auroc": ev.safe_auc((y == 1).astype(int), p[:, 1]),
        "malignant_sensitivity": float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)),
        "fairness": ev.fairness_multiclass(y[known], pred[known], dte["fst"].to_numpy()[known], 3)}
    # external — chỉ test
    out["external"] = {}
    for s in ("ddi", "pad"):
        pe, de = probs(clf, norm[s]), data[s][1]
        ev.save_preds(pd_dir / f"{run}__{s}.csv", de, pe, CLASSES)
        yb, pm, pb = de["label"].astype(int).to_numpy(), pe[:, 1], (pe.argmax(1) == 1).astype(int)
        out["external"][s] = {"overall": ev.binary_block(yb, pm, pb), **ev.tone_breakdown(de, pm, pb)}
    (a.out / f"{run}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    i = out["indomain"]
    print(f"[{run}] Fitz acc {i['accuracy']:.3f} mF1 {i['macro_f1']:.3f} AUROC {i['malignant_auroc']:.3f} | "
          f"DDI AUROC {out['external']['ddi']['overall']['auroc']:.3f} | PAD AUROC {out['external']['pad']['overall']['auroc']:.3f}")


if __name__ == "__main__":
    main()
