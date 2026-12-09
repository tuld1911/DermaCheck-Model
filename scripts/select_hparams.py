"""Chọn hyperparameter từ đợt dò (runs/fitz3h_*) — CHỈ dùng val macro-F1 của Fitzpatrick17k-C.

Thiết kế (cố định trước khi chạy, 2026-10-28):
  - Đổi từng yếu tố một quanh cấu hình luận văn (fitz3_convnext_tiny): lr pha 3 {5e-5, 1e-4*, 2e-4},
    focal γ {0, 1, 2*}, weight decay {0.01, 0.05*}; mỗi cấu hình 2 seed (42, 43).
    Cấu hình hiện tại: seed 42 = runs/fitz3_convnext_tiny, seed 43 = runs/fitz3x_seed43.
  - Điểm của một run = val macro-F1 tốt nhất (đúng tiêu chí chọn checkpoint). Điểm cấu hình = trung bình 2 seed.
  - Chỉ đổi một yếu tố nếu giá trị mới hơn giá trị hiện tại ≥ MARGIN (0,01 ≈ độ dao động val giữa các seed đã đo);
    ngược lại giữ nguyên. Test / DDI / PAD không được đọc ở bước này.
Nếu có yếu tố đổi → ghi configs/fitz3h_selected_s{42,43}.yaml (gộp các thay đổi) để train và đánh giá một lần.

    python scripts/select_hparams.py      → reports/hparam_search.md, reports/hparam_search.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARGIN = 0.01
CENTER = {42: "fitz3_convnext_tiny", 43: "fitz3x_seed43"}
FACTORS = {
    "Learning rate pha 3": {"current": "1e-4", "variants": {"5e-5": "lr3_5e-5", "2e-4": "lr3_2e-4"},
                            "apply": {"5e-5": ("lr: 1.0e-4, warmup: 2}", "lr: 5.0e-5, warmup: 2}"),
                                      "2e-4": ("lr: 1.0e-4, warmup: 2}", "lr: 2.0e-4, warmup: 2}")}},
    "Focal γ": {"current": "2", "variants": {"0": "gamma0", "1": "gamma1"},
                "apply": {"0": ("  gamma: 2.0 ", "  gamma: 0.0 "), "1": ("  gamma: 2.0 ", "  gamma: 1.0 ")}},
    "Weight decay": {"current": "0.05", "variants": {"0.01": "wd0.01"},
                     "apply": {"0.01": ("  weight_decay: 0.05", "  weight_decay: 0.01")}},
}


def best_val(run: str) -> tuple[float | None, int | None]:
    p = ROOT / "runs" / run / "train_log.csv"
    if not p.exists():
        return None, None
    d = pd.read_csv(p)
    i = d["val_macro_f1"].idxmax()
    return float(d.loc[i, "val_macro_f1"]), int(d.loc[i, "epoch"])


def main() -> None:
    center = {s: best_val(r)[0] for s, r in CENTER.items()}
    c_mean = sum(center.values()) / 2
    rows, decisions = [], {}
    for factor, f in FACTORS.items():
        options = {f["current"]: (center[42], center[43])}
        for val, key in f["variants"].items():
            options[val] = (best_val(f"fitz3h_{key}_s42")[0], best_val(f"fitz3h_{key}_s43")[0])
        means = {v: (a + b) / 2 for v, (a, b) in options.items() if a is not None and b is not None}
        best = max(means, key=means.get)
        chosen = best if best != f["current"] and means[best] - c_mean >= MARGIN else f["current"]
        decisions[factor] = chosen
        for v, (a, b) in options.items():
            m = means.get(v)
            rows.append({"Yếu tố": factor, "Giá trị": v + (" (hiện tại)" if v == f["current"] else ""),
                         "seed 42": a, "seed 43": b, "TB": m,
                         "Δ so hiện tại": None if m is None else m - c_mean,
                         "Chọn": "✓" if v == chosen else ""})

    df = pd.DataFrame(rows)
    fmt = lambda x: "—" if x is None or pd.isna(x) else (f"{x:+.4f}" if isinstance(x, float) and abs(x) < 0.5 else f"{x:.4f}")
    L = ["# Dò hyperparameter — ConvNeXt-Tiny, recipe luận văn (lấy mẫu cân bằng)", "",
         "Chọn **chỉ theo val macro-F1** của Fitzpatrick17k-C (điểm tốt nhất của mỗi run, trung bình 2 seed). "
         f"Một yếu tố chỉ được đổi nếu tốt hơn cấu hình hiện tại ≥ {MARGIN} (≈ độ dao động val giữa các seed đã đo). "
         "Test / DDI / PAD không dùng để chọn.", "",
         "| Yếu tố | Giá trị | val macro-F1 seed 42 | seed 43 | Trung bình | Δ so hiện tại | Chọn |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['Yếu tố']} | {r['Giá trị']} | {fmt(r['seed 42'])} | {fmt(r['seed 43'])} | {fmt(r['TB'])} | "
                 f"{fmt(r['Δ so hiện tại'])} | {r['Chọn']} |")
    changed = {k: v for k, v in decisions.items() if v != FACTORS[k]["current"]}
    L += ["", "**Quyết định:** " + (", ".join(f"{k} → {v}" for k, v in changed.items()) if changed
                                     else "giữ nguyên cấu hình luận văn (không giá trị nào hơn ≥ "
                                          f"{MARGIN}) — các hyperparameter hiện tại được xác nhận bằng thực nghiệm.")]
    (ROOT / "reports/hparam_search.md").write_text("\n".join(L) + "\n")
    (ROOT / "reports/hparam_search.json").write_text(json.dumps(
        {"margin": MARGIN, "decisions": decisions, "changed": changed, "center_mean": c_mean},
        indent=2, ensure_ascii=False))
    print("\n".join(L))

    if changed:
        base = (ROOT / "configs/fitz3_convnext_tiny.yaml").read_text(encoding="utf-8")
        for k, v in changed.items():
            old, new = FACTORS[k]["apply"][v]
            assert old in base, (k, old)
            base = base.replace(old, new)
        for seed in (42, 43):
            s = re.sub(r"^seed: \d+", f"seed: {seed}", base, count=1, flags=re.M)
            s = s.replace("dir: runs/fitz3_convnext_tiny", f"dir: runs/fitz3h_selected_s{seed}")
            s = s.replace("# ConvNeXt-Tiny (28M)", "# DÒ HYPERPARAMETER — cấu hình được chọn (" +
                          ", ".join(f"{k} = {v}" for k, v in changed.items()) + f"), seed {seed}. ConvNeXt-Tiny (28M)", 1)
            (ROOT / f"configs/fitz3h_selected_s{seed}.yaml").write_text(s, encoding="utf-8")
        print("→ configs/fitz3h_selected_s42.yaml, configs/fitz3h_selected_s43.yaml")


if __name__ == "__main__":
    main()
