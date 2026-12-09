"""So sánh các thí nghiệm (runs/fitz3x_*) với baseline fitz3_convnext_tiny — DDI và PAD chỉ là tập test.

Đọc xác suất từng ảnh do scripts/evaluate_external.py lưu, tính lại chỉ số và **bootstrap ghép cặp**
(cùng tập ảnh được lấy lại cho baseline và thí nghiệm) để có khoảng tin cậy 95% của chênh lệch trên DDI.
Run `fitz3x_seed43` (baseline, chỉ đổi seed) cho biết riêng ngẫu nhiên đã làm chỉ số dao động bao nhiêu.

    python scripts/compare_experiments.py            → reports/results_exp/comparison.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
LABEL = {"fitz3_convnext_tiny": "Baseline (luận văn)", "fitz3x_seed43": "Baseline, seed 43",
         "fitz3x_nomix": "Baseline, tắt mixup", "fitz3x_fine": "Nhãn chi tiết (Esteva)",
         "fitz3x_fairdisco": "FairDisCo (tắt mixup)", "fitz3x_color": "Đổi màu da (CIRCLe nhẹ)",
         "fitz3x_fine_color": "Nhãn chi tiết + đổi màu da",
         "fitz3x_sog": "Shades of Gray", "soup3_uniform": "Soup đều (6 model 3 lớp)",
         "soup3_greedy": "Soup greedy (3 lớp)", "soupfine_uniform": "Soup nhãn chi tiết (2 model)",
         "soupfine_greedy": "Soup greedy nhãn chi tiết",
         "fm_dinov2_b": "DINOv2-B + linear probe", "fm_dinov2_l": "DINOv2-L + linear probe",
         "fm_monet": "MONET + linear probe", "fm_panderm_l": "PanDerm-L + linear probe",
         "fm_panderm_b": "PanDerm-B + linear probe"}
LABEL.update({"soupfine6_uniform": "Soup 6 model nhãn chi tiết", "soupfine6_greedy": "Soup greedy 6 model nhãn chi tiết",
              "fitz3x_fine_b0": "EffNet-B0 nhãn chi tiết", "fitz3x_fine_r50": "ResNet-50 nhãn chi tiết",
              "fitz3x_fine_v2s": "EffNetV2-S nhãn chi tiết", "ens_fine_arch": "Ensemble: soup nhãn chi tiết + 3 backbone",
              "ens_soups": "Ensemble: soup 3 lớp + soup nhãn chi tiết", "ens_soups_arch": "Ensemble: 2 soup + 6 backbone",
              "ens_fine_arch_panderm": "Ensemble: soup nhãn chi tiết + 3 backbone + PanDerm", "ens_soups_arch_panderm": "Ensemble: 2 soup + 6 backbone + PanDerm"})
for _s in (44, 45):
    LABEL[f"fitz3x_fine_s{_s}"] = f"Nhãn chi tiết, seed {_s}"
    LABEL[f"fitz3x_fine_color_s{_s}"] = f"Nhãn chi tiết + đổi màu, seed {_s}"
for _k, _v in list(LABEL.items()):
    if _k.startswith("fm_"):
        LABEL[_k + "_fine"] = _v.replace("linear probe", "probe 114 bệnh")
TONES = {"12": "I–II", "34": "III–IV", "56": "V–VI"}


def auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def sens(y, pred):
    return ((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)


def load(preds_dir: Path, run: str, ds: str) -> pd.DataFrame | None:
    p = preds_dir / f"{run}__{ds}.csv"
    return pd.read_csv(p, keep_default_na=False) if p.exists() else None


def ext_metrics(df: pd.DataFrame) -> dict:
    y = df["label"].astype(int).to_numpy()
    p = df["p_malignant"].to_numpy()
    pred = (df["pred"] == "malignant").astype(int).to_numpy()
    out = {"auroc": auc(y, p), "sens": sens(y, pred),
           "spec": ((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)}
    if "tone" in df:
        for t in TONES:
            m = (df["tone"].astype(str) == t).to_numpy()
            if m.sum() >= 30:
                out[f"auroc_{t}"] = auc(y[m], p[m])
                out[f"sens_{t}"] = sens(y[m], pred[m])
    return out


def paired_bootstrap(base: pd.DataFrame, exp: pd.DataFrame, n: int = 2000, seed: int = 0) -> dict:
    """CI 95% của (thí nghiệm − baseline) cho AUROC tổng, AUROC V–VI và độ nhạy V–VI trên DDI."""
    assert (base["path"].to_numpy() == exp["path"].to_numpy()).all(), "hai file dự đoán khác thứ tự ảnh"
    y = base["label"].astype(int).to_numpy()
    pb, pe = base["p_malignant"].to_numpy(), exp["p_malignant"].to_numpy()
    db = (base["pred"] == "malignant").astype(int).to_numpy()
    de = (exp["pred"] == "malignant").astype(int).to_numpy()
    tone = base["tone"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(y))
    res = {"d_auroc": [], "d_auroc_56": [], "d_sens_56": []}
    dark = idx_all[tone == "56"]
    for _ in range(n):
        i = rng.choice(idx_all, len(idx_all))
        if len(np.unique(y[i])) == 2:
            res["d_auroc"].append(auc(y[i], pe[i]) - auc(y[i], pb[i]))
        j = rng.choice(dark, len(dark))
        if len(np.unique(y[j])) == 2:
            res["d_auroc_56"].append(auc(y[j], pe[j]) - auc(y[j], pb[j]))
            res["d_sens_56"].append(sens(y[j], de[j]) - sens(y[j], db[j]))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items()}


def fmt(v, ci=None):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{v:.3f}"
    if ci is not None:
        star = "\\*" if ci[0] > 0 or ci[1] < 0 else ""
        s += f" ({ci[0]:+.3f}…{ci[1]:+.3f}){star}"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="fitz3_convnext_tiny")
    ap.add_argument("--baseline-dir", type=Path, default=ROOT / "reports/results_fitz3")
    ap.add_argument("--exp-dir", type=Path, default=ROOT / "reports/results_exp")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    runs = [(a.baseline, a.baseline_dir)] + [(p.stem, a.exp_dir) for p in sorted(a.exp_dir.glob("*.json")) if p.stem.startswith(("fitz3x_", "soup", "fm_", "ens_"))]
    base_ddi = load(a.baseline_dir / "preds", a.baseline, "ddi")
    rows = []
    for run, d in runs:
        js = json.loads((d / f"{run}.json").read_text())
        ind = js["indomain"]
        row = {"run": run, "name": LABEL.get(run, run), "fitz_acc": ind["accuracy"], "fitz_mf1": ind["macro_f1"],
               "fitz_auroc": ind["malignant_auroc"], "PQD": ind["fairness"]["PQD"], "EOM": ind["fairness"]["EOM"]}
        ddi, pad = load(d / "preds", run, "ddi"), load(d / "preds", run, "pad")
        if ddi is not None:
            row.update({f"ddi_{k}": v for k, v in ext_metrics(ddi).items()})
            if run != a.baseline and base_ddi is not None:
                row["ci"] = paired_bootstrap(base_ddi, ddi, a.n_boot)
        if pad is not None:
            row["pad_auroc"] = ext_metrics(pad)["auroc"]
        rows.append(row)

    L = ["# Thí nghiệm cải thiện tổng quát hoá — ConvNeXt-Tiny, DDI / PAD chỉ dùng để test", "",
         "Mọi run: cùng recipe, cùng split Fitzpatrick17k-C, checkpoint chọn theo val macro-F1 (không nhìn DDI). "
         "Ngoặc = khoảng tin cậy 95% của **chênh lệch so với baseline** (bootstrap ghép cặp "
         f"{a.n_boot} lần trên DDI); \\* = khoảng không chứa 0. "
         "Đọc kết quả cạnh dòng *Baseline, seed 43*: chênh lệch nhỏ hơn mức dao động do seed thì chưa đủ để kết luận.", "",
         "**Trên DDI (656 ảnh, sinh thiết; 171 ác tính, 48 ở tông V–VI)**", "",
         "| Thí nghiệm | AUROC | AUROC V–VI | Độ nhạy V–VI | Độ nhạy | Độ đặc hiệu | AUROC I–II | AUROC III–IV |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = r.get("ci", {})
        L.append(f"| {r['name']} | {fmt(r.get('ddi_auroc'), ci.get('d_auroc'))} | "
                 f"{fmt(r.get('ddi_auroc_56'), ci.get('d_auroc_56'))} | {fmt(r.get('ddi_sens_56'), ci.get('d_sens_56'))} | "
                 f"{fmt(r.get('ddi_sens'))} | {fmt(r.get('ddi_spec'))} | {fmt(r.get('ddi_auroc_12'))} | {fmt(r.get('ddi_auroc_34'))} |")
    L += ["", "**Nội miền (test Fitzpatrick17k-C, 2 280 ảnh) và PAD-UFES-20**", "",
          "| Thí nghiệm | Accuracy | Macro-F1 | AUROC ác tính | PQD | EOM | PAD AUROC |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['name']} | {fmt(r['fitz_acc'])} | {fmt(r['fitz_mf1'])} | {fmt(r['fitz_auroc'])} | "
                 f"{fmt(r['PQD'])} | {fmt(r['EOM'])} | {fmt(r.get('pad_auroc'))} |")
    text = "\n".join(L) + "\n"
    a.exp_dir.mkdir(parents=True, exist_ok=True)
    (a.exp_dir / "comparison.md").write_text(text)
    pd.DataFrame([{k: v for k, v in r.items() if k != "ci"} for r in rows]).to_csv(a.exp_dir / "comparison.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
