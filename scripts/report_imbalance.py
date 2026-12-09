#!/usr/bin/env python3
"""Tổng hợp đợt thí nghiệm mất cân bằng / bài báo / kết hợp (2026-11) từ các file preds đã lưu.

Chỉ số theo tài liệu hướng dẫn: precision / recall / F1 từng lớp, AP (PR-AUC), confusion matrix, ghi rõ ngưỡng.
Quy tắc quyết định (ngưỡng) CHỈ chọn trên val Fitz-C; test / DDI / PAD không tham gia chọn.

    python scripts/report_imbalance.py      → reports/results_imb/summary.md (+ summary.json)
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / "reports/results_imb/preds", ROOT / "reports/results_exp/preds", ROOT / "reports/results_fitz3/preds"]
OUT = ROOT / "reports/results_imb"
C = ["p_benign", "p_malignant", "p_non-neoplastic"]
RNG = np.random.default_rng(0)

IMB = [("none", "Không xử lý (tự nhiên + CE)"), ("focal", "Chỉ focal loss γ=2"),
       ("cwinv", "Class weight nghịch tần suất"), ("cweff", "Class-balanced loss (Cui 2019)"),
       ("ros11", "Oversampling 1:1"), ("ros12", "Oversampling 1:2"), ("rus11", "Undersampling 1:1"),
       ("la", "Logit adjustment (Menon 2021)"), ("drw", "Deferred re-weighting (Cao 2019)")]
BASE = ("fitz3_convnext_tiny", "fitz3x_seed43")  # pipeline backbone = oversampling 1:1 + focal
ENS = {"ens_fine_arch": ["soupfine6_uniform", "fitz3x_fine_b0", "fitz3x_fine_r50", "fitz3x_fine_v2s"],
       "ens_fine_arch_swin": ["soupfine6_uniform", "fitz3x_fine_b0", "fitz3x_fine_r50", "fitz3x_fine_v2s",
                              "fitz3x_fine_swin"]}
for _n in ("ens_fine_arch_swin_wiseval", "ens_fine_arch_swin_wise050"):  # thành viên ghi trong json của ensemble
    _p = ROOT / f"reports/results_exp/{_n}.json"
    if _p.exists():
        ENS[_n] = json.loads(_p.read_text())["members"]


def load(run: str, split: str) -> pd.DataFrame | None:
    if run in ENS and split == "val":
        parts = [load(r, "val") for r in ENS[run]]
        if any(p is None for p in parts):
            return None
        out = parts[0].copy()
        out[C] = np.mean([p[C].to_numpy(float) for p in parts], axis=0)
        return out
    for d in DIRS:
        p = d / f"{run}__{split}.csv"
        if p.exists():
            return pd.read_csv(p, keep_default_na=False)
    return None


def P(df):
    return df[C].to_numpy(float)


# ----------------------------------------------------------------------------- quy tắc quyết định
def rule_weights(pv: np.ndarray, yv: np.ndarray) -> np.ndarray:
    """Trọng số lớp (w_lành, w_ác, 1) nhân vào xác suất, chọn trên val để tối đa macro-F1."""
    grid = np.round(np.arange(0.5, 3.01, 0.1), 2)
    best, bw = -1, np.ones(3)
    for wb, wm in product(grid, grid):
        w = np.array([wb, wm, 1.0])
        f = f1_score(yv, (pv * w).argmax(1), average="macro")
        if f > best + 1e-9:
            best, bw = f, w
    return bw


def rule_sens(pv: np.ndarray, yv: np.ndarray, target: float = 0.85) -> float:
    """Ngưỡng P(ác) lớn nhất sao cho recall ác tính trên val ≥ target (đặt trước = 0,85)."""
    s = np.sort(pv[yv == 1, 1])[::-1]
    return float(s[int(np.ceil(target * len(s))) - 1])


def predict(p: np.ndarray, rule) -> np.ndarray:
    if rule is None:
        return p.argmax(1)
    if isinstance(rule, np.ndarray):
        return (p * rule).argmax(1)
    pred = p[:, [0, 2]].argmax(1) * 2  # 0 → lành, 1 → 2 (không phải u)
    pred[p[:, 1] >= rule] = 1
    return pred


# ----------------------------------------------------------------------------- chỉ số
def metrics(run: str, rule=None) -> dict | None:
    di, dd, dp = load(run, "indomain"), load(run, "ddi"), load(run, "pad")
    if di is None or dd is None:
        return None
    p, y = P(di), di["label"].to_numpy(int)
    pr = predict(p, rule)
    out = {"acc": (pr == y).mean(), "mf1": f1_score(y, pr, average="macro"),
           "auroc": roc_auc_score(y == 1, p[:, 1]), "ap_mal": average_precision_score(y == 1, p[:, 1]),
           "ap_ben": average_precision_score(y == 0, p[:, 0]), "ap_non": average_precision_score(y == 2, p[:, 2])}
    for c, n in enumerate(("ben", "mal", "non")):
        tp = ((pr == c) & (y == c)).sum()
        out[f"rec_{n}"] = tp / max((y == c).sum(), 1)
        out[f"prec_{n}"] = tp / max((pr == c).sum(), 1)
        out[f"f1_{n}"] = f1_score(y == c, pr == c)
    out["miss_mal"] = int(((y == 1) & (pr != 1)).sum())
    out["fa_mal"] = int(((y != 1) & (pr == 1)).sum())
    out["cm"] = pd.crosstab(pd.Series(y), pd.Series(pr)).reindex(index=range(3), columns=range(3), fill_value=0).to_numpy().tolist()
    yd, pd_ = dd["label"].to_numpy(int), P(dd)
    md = predict(pd_, rule) == 1
    v = dd["tone"].to_numpy() == 56
    out.update(ddi=roc_auc_score(yd, pd_[:, 1]), ddi_ap=average_precision_score(yd, pd_[:, 1]),
               ddi_sens=md[yd == 1].mean(), ddi_spec=1 - md[yd == 0].mean(),
               ddi_v56=roc_auc_score(yd[v], pd_[v, 1]), ddi_v56_sens=md[v & (yd == 1)].mean())
    out["ddi_bal"] = (out["ddi_sens"] + out["ddi_spec"]) / 2
    if dp is not None:
        yp, pp = dp["label"].to_numpy(int), P(dp)
        mp = predict(pp, rule) == 1
        out.update(pad=roc_auc_score(yp, pp[:, 1]), pad_sens=mp[yp == 1].mean(), pad_spec=1 - mp[yp == 0].mean())
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def boot_ci(run_a: str, run_b: str, split: str, stat: str, n: int = 2000) -> tuple[float, float] | None:
    a, b = load(run_a, split), load(run_b, split)
    if a is None or b is None:
        return None
    y = a["label"].to_numpy(int)
    pa, pb = P(a), P(b)
    if split == "ddi56":
        pass
    vals = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y))
        if stat == "acc":
            vals.append((pb[i].argmax(1) == y[i]).mean() - (pa[i].argmax(1) == y[i]).mean())
        elif stat == "mf1":
            vals.append(f1_score(y[i], pb[i].argmax(1), average="macro") - f1_score(y[i], pa[i].argmax(1), average="macro"))
        elif stat == "auroc":
            yy = (y[i] == 1) if split == "indomain" else y[i]
            vals.append(roc_auc_score(yy, pb[i, 1]) - roc_auc_score(yy, pa[i, 1]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


def ci(c):
    if c is None:
        return ""
    s = "✓" if c[0] > 0 else ("✗" if c[1] < 0 else "")
    return f" ({f(c[0])}…{f(c[1])}){s}"


def mean_of(runs):
    ms = [metrics(r) for r in runs]
    ms = [m for m in ms if m]
    if not ms:
        return None
    keys = [k for k in ms[0] if k != "cm"]
    return {k: float(np.mean([m[k] for m in ms])) for k in keys} | {"n": len(ms)}


def main() -> None:
    L, J = [], {}
    L += ["# Đợt thí nghiệm 2026-11 — mất cân bằng, kỹ thuật từ bài báo, kết hợp", "",
          "ConvNeXt-Tiny, cùng pipeline backbone; chỉ đổi phần ghi ở cột đầu. Chọn checkpoint theo val macro-F1; "
          "quy tắc quyết định chọn trên val; DDI / PAD chỉ test. ✓ / ✗ = khoảng tin cậy 95% (bootstrap ghép cặp) "
          "của chênh lệch không chứa 0.", ""]

    # ---------- (I) phương pháp mất cân bằng khi train, trung bình 2 seed ----------
    L += ["## I. Xử lý mất cân bằng khi train (trung bình seed 42 & 43)", "",
          "| Phương pháp | Acc | Macro-F1 | Recall lành / ác / không u | Precision ác | AP ác | AUROC ác | DDI AUROC | DDI V–VI | DDI bal. acc | PAD |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = [("base", "**Pipeline backbone** (oversampling 1:1 + focal)", list(BASE))] + \
           [(k, d, [f"fitz3i_{k}_s42", f"fitz3i_{k}_s43"]) for k, d in IMB]
    for key, desc, runs in rows:
        m = mean_of(runs)
        if not m:
            continue
        J[f"imb_{key}"] = m
        L.append(f"| {desc} | {f(m['acc'])} | {f(m['mf1'])} | {f(m['rec_ben'],2)} / {f(m['rec_mal'],2)} / {f(m['rec_non'],2)} | "
                 f"{f(m['prec_mal'],2)} | {f(m['ap_mal'])} | {f(m['auroc'])} | {f(m['ddi'])} | {f(m['ddi_v56'])} | "
                 f"{f(m['ddi_bal'])} | {f(m.get('pad'))} |")
    L += ["", "Chênh lệch so với **không xử lý** (seed 42, CI 95%):", "",
          "| Phương pháp | Δ acc | Δ macro-F1 | Δ AUROC ác | Δ DDI AUROC |", "|---|---|---|---|---|"]
    for key, desc in IMB[1:] + [("base", "Pipeline backbone")]:
        b = "fitz3_convnext_tiny" if key == "base" else f"fitz3i_{key}_s42"
        if load(b, "indomain") is None or load("fitz3i_none_s42", "indomain") is None:
            continue
        L.append(f"| {desc} | {ci(boot_ci('fitz3i_none_s42', b, 'indomain', 'acc'))} | "
                 f"{ci(boot_ci('fitz3i_none_s42', b, 'indomain', 'mf1'))} | "
                 f"{ci(boot_ci('fitz3i_none_s42', b, 'indomain', 'auroc'))} | {ci(boot_ci('fitz3i_none_s42', b, 'ddi', 'auroc'))} |")

    # ---------- (I) hậu xử lý trên không gian đặc trưng ----------
    for tag, title in (("none_s42", "backbone train KHÔNG cân bằng (fitz3i_none_s42) — đúng thiết lập cRT"),
                       ("base", "backbone của pipeline backbone (fitz3_convnext_tiny)")):
        jf = OUT / f"crt_{tag}.json"
        if not jf.exists():
            continue
        cj = json.loads(jf.read_text())
        L += ["", f"## I-b. Train lại lớp phân loại trên đặc trưng 768 chiều — {title}", "",
              f"Chọn theo CV 5-fold trên train: **{cj['cv_best']}**; theo val: **{cj['val_best']}**. "
              "Resampling chỉ trong training fold (imblearn Pipeline).", "",
              "| Đầu phân loại | CV macro-F1 | CV AP ác | Val macro-F1 | Test acc | Test macro-F1 | Recall ác | AP ác | DDI AUROC | DDI V–VI | DDI bal. acc |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for h, hv in cj["heads"].items():
            m = metrics(f"crt_{tag}_{h}")
            if not m:
                continue
            J[f"crt_{tag}_{h}"] = m | hv
            L.append(f"| {h} | {f(hv['cv_macro_f1'])} ± {f(hv['cv_macro_f1_std'])} | {f(hv['cv_ap_malignant'])} | "
                     f"{f(hv['val_macro_f1'])} | {f(m['acc'])} | {f(m['mf1'])} | {f(m['rec_mal'],2)} | {f(m['ap_mal'])} | "
                     f"{f(m['ddi'])} | {f(m['ddi_v56'])} | {f(m['ddi_bal'])} |")

    # ---------- (C) quy tắc quyết định chọn trên val ----------
    L += ["", "## C. Quy tắc quyết định chọn trên val (AUROC không đổi — chỉ đổi điểm cắt)", "",
          "- **argmax**: mặc định. **w-F1**: nhân xác suất với trọng số lớp (w_lành, w_ác, 1) tối đa val macro-F1. "
          "**sens 0,85**: gọi ác khi P(ác) ≥ t, t lớn nhất để recall ác trên val ≥ 0,85 (mục tiêu đặt trước).", "",
          "| Model | Quy tắc (giá trị chọn trên val) | Test acc | Macro-F1 | Recall / precision ác | Bỏ sót / báo động giả | DDI độ nhạy / đặc hiệu | DDI bal. acc | Độ nhạy V–VI | PAD nhạy / đặc hiệu |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for run in ["fitz3_convnext_tiny", "fitz3i_none_s42", "soupfine6_uniform", "fitz3x_fine_color",
                "ens_fine_arch", "ens_fine_arch_swin", "ens_fine_arch_swin_wiseval"]:
        dv = load(run, "val")
        if dv is None or load(run, "indomain") is None:
            continue
        pv, yv = P(dv), dv["label"].to_numpy(int)
        for name, rule in (("argmax", None), ("w-F1", rule_weights(pv, yv)), ("sens 0,85", rule_sens(pv, yv))):
            m = metrics(run, rule)
            if not m:
                continue
            J[f"rule_{run}_{name}"] = m
            rv = ("" if rule is None else f" (w = {rule[0]:.1f} / {rule[1]:.1f})" if isinstance(rule, np.ndarray)
                  else f" (t = {rule:.3f})")
            L.append(f"| {run} | {name}{rv} | {f(m['acc'])} | {f(m['mf1'])} | {f(m['rec_mal'],2)} / {f(m['prec_mal'],2)} | "
                     f"{m['miss_mal']} / {m['fa_mal']} | {f(m['ddi_sens'],2)} / {f(m['ddi_spec'],2)} | {f(m['ddi_bal'])} | "
                     f"{f(m['ddi_v56_sens'],2)} | {f(m.get('pad_sens'),2)} / {f(m.get('pad_spec'),2)} |")

    # ---------- (P/C) kỹ thuật từ bài báo, ensemble mới ----------
    L += ["", "## P / C. Kỹ thuật từ bài báo và ensemble mới (so với pipeline backbone)", "",
          "| Run | Acc | Macro-F1 | AUROC ác | AP ác | DDI AUROC | Δ DDI (CI) | DDI V–VI | PAD |", "|---|---|---|---|---|---|---|---|---|"]
    for run, desc in [("fitz3_convnext_tiny", "Pipeline backbone"), ("fitz3p_swa", "SWA run — checkpoint tốt nhất"),
                      ("fitz3p_swa_swa", "SWA — trung bình epoch 20–32"), ("fitz3p_res384", "Độ phân giải 384"),
                      ("fitz3_convnext_tiny_wise050", "WiSE-FT α=0,5 (backbone)"),
                      ("fitz3_convnext_tiny_wiseval", "WiSE-FT α theo val (backbone)"),
                      ("soupfine6_uniform", "Soup 6 nhãn chi tiết"),
                      ("soupfine6_uniform_wise050", "WiSE-FT α=0,5 (soup)"), ("soupfine6_uniform_wiseval", "WiSE-FT α theo val (soup)"),
                      ("fitz3x_fine_swin", "Swin-T nhãn chi tiết"), ("ens_fine_arch", "Ensemble soup + 3 backbone"),
                      ("ens_fine_arch_swin", "Ensemble soup + 3 backbone + Swin-T"),
                      ("fitz3x_fine_b0_wiseval", "WiSE-FT α theo val (B0)"), ("fitz3x_fine_r50_wiseval", "WiSE-FT α theo val (R50)"),
                      ("fitz3x_fine_v2s_wiseval", "WiSE-FT α theo val (V2-S)"), ("fitz3x_fine_swin_wiseval", "WiSE-FT α theo val (Swin-T)"),
                      ("ens_fine_arch_swin_wiseval", "Ensemble trên, mỗi thành viên WiSE-FT α theo val"),
                      ("ens_fine_arch_swin_wise050", "Ensemble trên, mọi thành viên WiSE-FT α=0,5")]:
        m = metrics(run)
        if not m:
            continue
        J[f"p_{run}"] = m
        d = "" if run == "fitz3_convnext_tiny" else ci(boot_ci("fitz3_convnext_tiny", run, "ddi", "auroc"))
        L.append(f"| {desc} (`{run}`) | {f(m['acc'])} | {f(m['mf1'])} | {f(m['auroc'])} | {f(m['ap_mal'])} | "
                 f"{f(m['ddi'])} | {d} | {f(m['ddi_v56'])} | {f(m.get('pad'))} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    (OUT / "summary.json").write_text(json.dumps(J, indent=2))
    print("\n".join(L))


if __name__ == "__main__":
    main()
