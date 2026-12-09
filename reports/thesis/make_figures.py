#!/usr/bin/env python3
"""Sinh hình cho luận văn (PNG, nền trắng, để in).

  python reports/thesis/make_figures.py data       # phân bố dữ liệu
  python reports/thesis/make_figures.py diagrams   # sơ đồ pipeline + kiến trúc hệ thống
  python reports/thesis/make_figures.py results    # đường cong train, confusion matrix, tông da, ROC

Màu phân loại: bảng mặc định đã kiểm định (dataviz skill) — slot 1–4 theo thứ tự cố định.
Màu tông da: 6 màu thang Fitzpatrick (giống ứng dụng). Văn bản luôn dùng màu mực, không dùng màu series.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/thesis/figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID = "#1b2a2f", "#4d5f63", "#7c8c8f", "#e3e8e6"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # slot 1–4 (validated, light)
TONES = ["#F3D8C2", "#E3B993", "#C99466", "#A06C45", "#734A2F", "#46291B"]
SCRUB, SCRUB_WASH = "#2f6f62", "#e6f0ed"
CLASSES = ["benign", "malignant", "non-neoplastic"]
CLASS_NAME = {"benign": "Benign", "malignant": "Malignant", "non-neoplastic": "Non-neoplastic"}
MODEL_NAME = {"effnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50",
              "convnext_tiny": "ConvNeXt-Tiny", "effnetv2s": "EfficientNetV2-S"}
MODELS = list(MODEL_NAME)
ROMAN = ["I", "II", "III", "IV", "V", "VI"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)
    print("  ✓", OUT / name)


def fig_examples() -> None:
    """Ảnh ví dụ 3 nhóm (chỉ PAD-UFES-20 CC BY 4.0 và Fitzpatrick17k-C; KHÔNG dùng DDI)."""
    from PIL import Image
    src = ROOT / "demo_images"
    items = [("01_ac_tinh_u_hac_to.png", "Malignant", "Melanoma", "PAD-UFES-20"),
             ("02_ac_tinh_ung_thu_te_bao_day.png", "Malignant", "Basal cell carcinoma", "PAD-UFES-20"),
             ("03_lanh_tinh_day_sung_tiet_ba.png", "Benign", "Seborrheic keratosis", "PAD-UFES-20"),
             ("04_khong_phai_khoi_u_vay_nen.jpg", "Non-neoplastic", "Psoriasis", "Fitzpatrick17k-C"),
             ("05_khong_phai_khoi_u_cham.jpg", "Non-neoplastic", "Eczema", "Fitzpatrick17k-C")]
    fig, axes = plt.subplots(1, len(items), figsize=(13, 3.9))
    for ax, (f, cls, diag, ds) in zip(axes, items):
        im = Image.open(src / f).convert("RGB")
        w, h = im.size; m = min(w, h)
        im = im.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2)).resize((512, 512))
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(cls, fontsize=18)
        ax.set_xlabel(f"{diag}\n{ds}", fontsize=15, color=INK2)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_examples.png")


# ============================================================== data
def fig_distribution() -> None:
    df = pd.concat([pd.read_csv(ROOT / f"data/splits_fitz3/{s}.csv") for s in ("train", "val", "test")],
                   ignore_index=True)
    df["cls"] = df["label"].map(dict(enumerate(CLASSES)))
    tab = pd.crosstab(df["fst"], df["cls"]).reindex(range(0, 7), fill_value=0)[CLASSES]
    labels = ["Unknown"] + ROMAN
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for i, c in enumerate(CLASSES):
        ax.bar(x, tab[c].values, 0.62, bottom=bottom, color=SERIES[i], edgecolor="white",
               linewidth=1.5, label=CLASS_NAME[c])
        bottom += tab[c].values
    for xi, tot in zip(x, bottom):
        ax.text(xi, tot + 40, f"{int(tot):,}", ha="center", va="bottom", fontsize=9, color=INK)
    # dải tông da: nằm ngay dưới trục, nhãn I–VI đẩy xuống dưới dải
    trans = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for i in range(6):
        ax.add_patch(plt.Rectangle((i + 1 - 0.31, -0.055), 0.62, 0.035, color=TONES[i],
                                   transform=trans, clip_on=False))
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", pad=22, length=0)
    ax.set_xlabel("Fitzpatrick skin type")
    ax.set_ylabel("Number of images")
    ax.set_ylim(0, bottom.max() * 1.12)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    ax.set_title("Fitzpatrick17k-C: lesion category by skin type (n = 11,394)", loc="left", pad=26)
    save(fig, "fig_distribution.png")


# ============================================================== diagrams
def _box(ax, x, y, w, h, title, lines=(), fc="white", ec=MUTED, title_color=INK, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=9.5,
            fontweight="bold", color=title_color)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.44 - i * 0.24, ln, ha="center", va="top", fontsize=8, color=INK2)


def _arrow(ax, x1, y1, x2, y2, text=None, color=INK2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                 color=color, lw=1.3, linestyle=ls))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.08, text, ha="center", va="bottom", fontsize=7.5, color=INK2)


def fig_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.set_xlim(0, 15.4); ax.set_ylim(0, 5.6); ax.axis("off")
    y, h = 2.05, 1.55
    _box(ax, 0.1, y, 2.1, h, "Clinical image", ["RGB photograph", "(JPEG / PNG)"])
    _box(ax, 2.6, y, 3.0, h, "Preprocessing", ["Resize + centre crop", "ImageNet normalisation", "Train: flips, RandAugment,", "mixup / CutMix"])
    _box(ax, 6.0, 1.75, 3.3, 2.15, "Pre-trained backbone", ["EfficientNet-B0 · ResNet-50", "ConvNeXt-Tiny", "EfficientNetV2-S", "Progressive unfreezing:", "head → last 2 stages → all"],
         fc=SCRUB_WASH, ec=SCRUB, title_color=SCRUB)
    _box(ax, 9.7, y, 2.3, h, "Classifier head", ["Global pooling", "Dropout 0.3", "FC → 3 logits"])
    _box(ax, 12.4, y, 2.9, h, "Output (softmax)", ["P(benign)", "P(malignant)", "P(non-neoplastic)"])
    for x1, x2 in ((2.2, 2.6), (5.6, 6.0), (9.3, 9.7), (12.0, 12.4)):
        _arrow(ax, x1, y + h / 2, x2, y + h / 2)
    _box(ax, 9.4, 4.35, 3.6, 1.15, "Training", ["Focal loss (γ = 2) · AdamW", "balanced or natural sampling"], ec=SERIES[1])
    _box(ax, 9.4, 0.1, 3.6, 1.15, "Evaluation / inference", ["TTA: original + h-flip + v-flip", "→ averaged probabilities"], ec=SERIES[0])
    _arrow(ax, 13.85, y + h, 13.0, 4.9, ls="--", color=SERIES[1])
    _arrow(ax, 13.85, y, 13.0, 0.7, ls="--", color=SERIES[0])
    ax.text(13.6, 4.35, "loss", fontsize=8, color=INK2); ax.text(13.6, 1.05, "TTA", fontsize=8, color=INK2)
    save(fig, "fig_pipeline.png")


def fig_convnext() -> None:
    """Kiến trúc ConvNeXt-Tiny (model đã chọn) + chi tiết một khối ConvNeXt."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.set_xlim(0, 16.6); ax.set_ylim(0, 6.1); ax.axis("off")
    ax.text(0.1, 6.05, "(a) Overall structure", fontsize=10, fontweight="bold", color=INK, va="top")
    y, h = 3.75, 1.65
    boxes = [(0.1, 1.55, "Input", ["224×224×3"], "white", MUTED, INK),
             (1.95, 1.65, "Stem", ["Conv 4×4, s4", "LayerNorm", "56×56×96"], "white", MUTED, INK),
             (3.95, 1.75, "Stage 1", ["3 blocks", "56×56×96"], SCRUB_WASH, SCRUB, SCRUB),
             (6.05, 1.75, "Stage 2", ["3 blocks", "28×28×192"], SCRUB_WASH, SCRUB, SCRUB),
             (8.15, 1.75, "Stage 3", ["9 blocks", "14×14×384"], SCRUB_WASH, SCRUB, SCRUB),
             (10.25, 1.75, "Stage 4", ["3 blocks", "7×7×768"], SCRUB_WASH, SCRUB, SCRUB),
             (12.35, 2.0, "Head (new)", ["Global avg pool", "LayerNorm", "Dropout 0.3", "FC 768 → 3"], "white", SERIES[1], INK),
             (14.7, 1.8, "Softmax", ["P(benign)", "P(malignant)", "P(non-neo.)"], "white", MUTED, INK)]
    for x, w, t, ln, fc, ec, tc in boxes:
        _box(ax, x, y, w, h, t, ln, fc=fc, ec=ec, title_color=tc)
    for (x1, w1, *_), (x2, *_r) in zip(boxes, boxes[1:]):
        _arrow(ax, x1 + w1, y + h / 2, x2, y + h / 2)
    for x in (5.7, 7.8, 9.9):
        ax.text(x + 0.17, y - 0.12, "down-\nsample", ha="center", va="top", fontsize=7, color=INK2)
    ax.text(8.15, y - 0.62, "Downsampling between stages: LayerNorm + Conv 2×2, stride 2 (resolution ÷2, channels ×2)",
            ha="center", va="top", fontsize=8, color=INK2)
    ax.text(0.1, 2.45, "(b) ConvNeXt block", fontsize=10, fontweight="bold", color=INK, va="top")
    yb, hb = 0.3, 1.1
    blk = [(0.9, 1.8, "DW conv 7×7", ["C channels"]),
           (3.0, 1.55, "LayerNorm", []),
           (4.85, 1.6, "1×1 conv", ["C → 4C"]),
           (6.75, 1.2, "GELU", []),
           (8.25, 1.6, "1×1 conv", ["4C → C"]),
           (10.15, 1.75, "Layer scale", ["γ ⊙ ·"]),
           (12.2, 1.65, "Drop path", ["p = 0.2"])]
    for x, w, t, ln in blk:
        _box(ax, x, yb, w, hb, t, ln)
    ax.text(0.35, yb + hb / 2, "x", ha="center", va="center", fontsize=12, color=INK, style="italic")
    _arrow(ax, 0.5, yb + hb / 2, 0.9, yb + hb / 2)
    for (x1, w1, *_), (x2, *_r) in zip(blk, blk[1:]):
        _arrow(ax, x1 + w1, yb + hb / 2, x2, yb + hb / 2)
    ax.add_patch(plt.Circle((14.65, yb + hb / 2), 0.22, fc="white", ec=INK2, lw=1.3))
    ax.text(14.65, yb + hb / 2, "+", ha="center", va="center", fontsize=13, color=INK)
    _arrow(ax, 13.85, yb + hb / 2, 14.43, yb + hb / 2)
    _arrow(ax, 14.87, yb + hb / 2, 15.4, yb + hb / 2)
    ax.text(15.55, yb + hb / 2, "y", ha="center", va="center", fontsize=12, color=INK, style="italic")
    ax.plot([0.6, 0.6, 14.65], [yb + hb / 2, yb + hb + 0.4, yb + hb + 0.4], color=INK2, lw=1.3)
    _arrow(ax, 14.65, yb + hb + 0.4, 14.65, yb + hb / 2 + 0.22)
    ax.text(7.6, yb + hb + 0.47, "residual (identity) connection", ha="center", va="bottom", fontsize=8, color=INK2)
    save(fig, "fig_convnext.png")


def fig_architecture() -> None:
    """Kiến trúc 8 lớp của hệ thống đã triển khai, kèm trạng thái của từng lớp."""
    fig, ax = plt.subplots(figsize=(13, 9.3))
    W, H = 17.6, 12.6
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    RUN, PART, OFF = ("running", SERIES[2]), ("partial", SERIES[3]), ("offline\n(training PC)", MUTED)
    rows = [  # (số, tên lớp, trạng thái, [(tiêu đề, dòng...), ...])
        (7, "Presentation", RUN, [
            ("Web application", ["React 19 + Vite · served by the API", "login · history · check · result slip", "\"About the model\" (incl. DDI by skin type)"]),
            ("Mobile application", ["Expo / React Native (iOS + Android)", "camera or gallery · downscale ≤ 1280 px", "token in Keychain / Keystore"])]),
        (5, "Serving", RUN, [
            ("FastAPI REST API", ["/api/predict · /api/model · /api/models · /api/health", "/api/auth/* · /api/history · /api/monitoring", "input validation (type, ≤ 10 MB) · bearer tokens · CORS"])]),
        (3, "Explainability\n& safety", RUN, [
            ("Grad-CAM", ["heat-map over the", "last feature map"]),
            ("Malignancy risk", ["high ≥ 0.5 · medium ≥ 0.2", "+ advice text"]),
            ("Uncertainty flag", ["confidence < 0.6", "or entropy > 0.85"]),
            ("Image-quality checks", ["too small / dark /", "bright / uniform"])]),
        (6, "Persistence", RUN, [
            ("SQLite", ["users (PBKDF2) · sessions (hashed tokens)", "analyses = per-user history (≤ 200)", "predictions = monitoring log (no images, no user)"])]),
        (4, "MLOps", PART, [
            ("Model registry", ["registry.json: version,", "stage, SHA-256, metrics,", "reference distribution"]),
            ("MLflow", ["12 imported runs:", "params, curves, test +", "external metrics · registry"]),
            ("Monitoring", ["prediction log → PSI drift", "vs test-set distribution", "/api/monitoring · CLI report"]),
            ("Not implemented", ["CI/CD pipeline", "automated retraining", "alerting"])]),
        (2, "Model", OFF, [
            ("Trained checkpoints (best.pt)", ["ConvNeXt-Tiny = production", "3 archived backbones", "architecture · classes · input size inside"]),
            ("Training pipeline", ["PyTorch + timm · progressive fine-tuning", "focal loss · class-balanced sampling · TTA", "RTX 4060 8 GB (offline)"])]),
        (1, "Data", OFF, [
            ("Fitzpatrick17k-C", ["official partition", "train 7,975 · val 1,139 · test 2,280", "3 classes + Fitzpatrick type"]),
            ("External test sets", ["DDI 656 (biopsy-proven)", "PAD-UFES-20 2,298 (smartphone)", "never used for training"]),
            ("Preprocessing", ["resize · centre crop · ImageNet norm", "train only: crop, flips, RandAugment,", "colour jitter, erasing, mixup / CutMix"])]),
    ]
    x0, x1 = 3.05, 15.15          # vùng thành phần
    rh, gap, top = 1.22, 0.52, H - 0.35
    ys = {}
    for i, (num, name, (status, scol), comps) in enumerate(rows):
        y = top - (i + 1) * rh - i * gap
        ys[num] = y
        band = SCRUB_WASH if status == "running" else ("#fdf3dc" if status == "partial" else "#f2f4f4")
        status_txt = status
        ax.add_patch(FancyBboxPatch((0.1, y - 0.06), W - 0.2, rh + 0.12, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=band, ec="none", zorder=0))
        ax.add_patch(matplotlib.patches.Circle((0.52, y + rh / 2), 0.27, fc=INK, ec="none"))
        ax.text(0.52, y + rh / 2, str(num), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        ax.text(0.92, y + rh / 2, name, ha="left", va="center", fontsize=10, fontweight="bold", color=INK, linespacing=1.1)
        n = len(comps)
        cw = (x1 - x0 - 0.18 * (n - 1)) / n
        for j, (t, lines) in enumerate(comps):
            cx = x0 + j * (cw + 0.18)
            dashed = t == "Not implemented"
            _box(ax, cx, y, cw, rh, t, lines, fc="white", ec=MUTED if dashed else (SCRUB if status == "running" else MUTED),
                 title_color=MUTED if dashed else INK, lw=1.0)
            if dashed:
                ax.patches[-1].set_linestyle((0, (3, 2)))
        ch = 0.62 if "\n" in status_txt else 0.44
        ax.add_patch(FancyBboxPatch((15.4, y + rh / 2 - ch / 2), 2.0, ch, boxstyle="round,pad=0,rounding_size=0.2",
                                    fc="white", ec=scol, lw=1.4))
        ax.text(16.4, y + rh / 2, status_txt, ha="center", va="center", fontsize=7.6, color=INK, fontweight="bold",
                linespacing=1.1)

    # luồng chính giữa các lớp
    def link(a, b, text, xa=9.1):
        _arrow(ax, xa, ys[a] - 0.02, xa, ys[b] + rh + 0.02, style="<|-|>")
        ax.text(xa + 0.12, (ys[a] + ys[b] + rh) / 2, text, fontsize=7.4, color=INK2, va="center")
    link(7, 5, "REST / JSON over HTTP (LAN) — image upload, bearer token")
    link(5, 3, "inference + TTA → probabilities, risk, warnings, Grad-CAM")
    link(3, 6, "signed-in result → history; every prediction → log")
    link(6, 4, "log read by monitoring · results carry model_version")
    link(4, 2, "registry pins checkpoint + SHA-256; MLflow records runs")
    link(2, 1, "train / validate / test (offline)")

    # lớp 8 — đóng gói: khung bao các lớp chạy trong container
    yb, yt = ys[6] - 0.12, ys[5] + rh + 0.1
    ax.add_patch(FancyBboxPatch((2.85, yb), 12.5, yt - yb, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="none", ec=SERIES[0], lw=1.6, ls=(0, (5, 3))))
    ax.add_patch(matplotlib.patches.Circle((3.12, yb), 0.22, fc=SERIES[0], ec="none"))
    ax.text(3.12, yb, "8", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.text(3.42, yb, "Packaging — Docker Compose (api + mlflow)",
            fontsize=8, color=SERIES[0], va="center", fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(0.15, ys[1] - 0.45, "Layer 8 (dashed): the api container holds layers 3, 5 and 6 plus the web build, with a data volume "
            "for SQLite; MLflow runs in a second container. Native alternative on the Mac: app/run_server_mac.sh (Apple MPS).\n"
            "Mobile: native iOS build (Xcode, unsigned IPA) installed with SideStore; Expo Go for development; no store build was made.",
            fontsize=7.6, color=MUTED, va="top", linespacing=1.4)
    save(fig, "fig_architecture.png")


# ============================================================== results
def _load(run: str) -> dict | None:
    p = ROOT / f"reports/results_fitz3/{run}.json"
    return json.loads(p.read_text()) if p.exists() else None


def fig_curves(prefix: str = "fitz3") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for i, m in enumerate(MODELS):
        log = ROOT / f"runs/{prefix}_{m}/train_log.csv"
        if not log.exists():
            continue
        d = pd.read_csv(log)
        for ax, col in zip(axes, ("val_acc", "val_macro_f1")):
            ax.plot(d["epoch"], d[col], color=SERIES[i], lw=2, label=MODEL_NAME[m])
            ax.text(d["epoch"].iloc[-1] + 0.4, d[col].iloc[-1], MODEL_NAME[m], fontsize=7.5,
                    color=INK2, va="center")
    for ax, t in zip(axes, ("Validation accuracy", "Validation macro-F1")):
        ax.set_title(t, loc="left"); ax.set_xlabel("Epoch")
        for b in (3.5, 8.5):  # ranh giới 3 pha
            ax.axvline(b, color=MUTED, lw=0.8, ls=":")
        ax.set_xlim(0.5, 40)
    axes[0].text(1, axes[0].get_ylim()[1], "head", fontsize=7, color=MUTED, va="top")
    axes[0].text(4.2, axes[0].get_ylim()[1], "last 2", fontsize=7, color=MUTED, va="top")
    axes[0].text(9.2, axes[0].get_ylim()[1], "all layers", fontsize=7, color=MUTED, va="top")
    axes[1].legend(loc="lower right", fontsize=8)
    save(fig, f"fig_curves_{prefix}.png")


def fig_confusion(run: str) -> None:
    r = _load(run)
    if not r:
        return
    cm = np.array(r["indomain"]["confusion_matrix"])
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.grid(False)
    ax.imshow(norm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#ffffff", SCRUB]), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]*100:.1f}%", ha="center", va="center", fontsize=9,
                    color="white" if norm[i, j] > 0.55 else INK)
    names = [CLASS_NAME[c] for c in CLASSES]
    ax.set_xticks(range(3), names, rotation=15); ax.set_yticks(range(3), names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, f"fig_cm_{run}.png")


def fig_tone_accuracy(runs: list[str], labels: list[str]) -> None:
    data = [(lab, _load(r)) for r, lab in zip(runs, labels)]
    data = [(lab, d) for lab, d in data if d]
    if not data:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    n = len(data); w = 0.8 / n
    for k, (lab, d) in enumerate(data):
        acc = d["indomain"]["fairness"]["acc_by_fst"]
        vals = [acc.get(str(t), np.nan) for t in range(1, 7)]
        xs = np.arange(6) + (k - (n - 1) / 2) * w
        ax.bar(xs, vals, w * 0.92, color=SERIES[k], edgecolor="white", linewidth=1.5, label=lab)
    for i in range(6):
        ax.add_patch(plt.Rectangle((i - 0.4, -0.085), 0.8, 0.035, color=TONES[i], clip_on=False))
    ax.set_xticks(range(6), ROMAN); ax.set_ylim(0, 1); ax.set_ylabel("Accuracy")
    ax.set_xlabel("Fitzpatrick skin type", labelpad=12)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=8, ncol=n)
    ax.set_title("In-domain accuracy by skin type (Fitzpatrick17k-C test)", loc="left")
    save(fig, "fig_tone_accuracy.png")


def fig_roc(run: str) -> None:
    from sklearn.metrics import roc_auc_score, roc_curve
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, ds, title in zip(axes, ("ddi", "pad"), ("DDI (biopsy-confirmed)", "PAD-UFES-20")):
        p = ROOT / f"reports/results_fitz3/preds/{run}__{ds}.csv"
        if not p.exists():
            ax.axis("off"); continue
        d = pd.read_csv(p, keep_default_na=False)
        groups = [("All", np.ones(len(d), bool))] + [
            (g, (d["tone"].astype(str) == g).to_numpy()) for g in ("12", "34", "56")]
        for gi, (g, m) in enumerate(groups):
            y, s = d["label"].to_numpy()[m], d["p_malignant"].to_numpy()[m]
            if m.sum() < 20 or len(np.unique(y)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y, s)
            name = "All" if g == "All" else {"12": "I–II", "34": "III–IV", "56": "V–VI"}[g]
            color = INK if g == "All" else TONES[{"12": 1, "34": 3, "56": 5}[g]]
            ax.plot(fpr, tpr, color=color, lw=2.2 if g == "All" else 1.8,
                    label=f"{name} (AUROC {roc_auc_score(y, s):.3f}, n={m.sum()})")
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
        ax.set_title(title, loc="left"); ax.set_xlabel("False positive rate"); ax.set_ylabel("Sensitivity")
        ax.legend(loc="lower right", fontsize=7.5)
        ax.set_aspect("equal")
    save(fig, f"fig_roc_{run}.png")


def fig_external_by_tone(prefix: str = "fitz3", ds: str = "ddi") -> None:
    """AUROC và độ nhạy ác tính trên tập ngoài, theo nhóm tông da, cho 4 model."""
    groups, gname = ["12", "34", "56"], ["I–II", "III–IV", "V–VI"]
    rows = [(MODEL_NAME[m], _load(f"{prefix}_{m}")) for m in MODELS]
    rows = [(n, d) for n, d in rows if d and ds in d["external"]]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    n = len(rows); w = 0.8 / n
    for ax, key, title in zip(axes, ("auroc", "sensitivity"),
                              (f"{ds.upper()}: AUROC by skin-type group", f"{ds.upper()}: malignant sensitivity by group")):
        for k, (name, d) in enumerate(rows):
            vals = [d["external"][ds]["by_tone"].get(g, {}).get(key) or np.nan for g in groups]
            xs = np.arange(3) + (k - (n - 1) / 2) * w
            ax.bar(xs, vals, w * 0.92, color=SERIES[k], edgecolor="white", linewidth=1.5, label=name)
        trans = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
        for i, ti in enumerate((1, 3, 5)):
            ax.add_patch(plt.Rectangle((i - 0.4, -0.055), 0.8, 0.035, color=TONES[ti], transform=trans, clip_on=False))
        ax.tick_params(axis="x", pad=18, length=0)
        ax.set_xticks(range(3), gname); ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
        if key == "auroc":
            ax.axhline(0.5, color=MUTED, lw=1, ls="--"); ax.text(2.45, 0.51, "chance", fontsize=7.5, color=MUTED, ha="right")
        ax.set_title(title, loc="left")
    axes[1].legend(loc="upper right", fontsize=7.5)
    save(fig, f"fig_{ds}_by_tone_{prefix}.png")


# ============================================================== UML: sequence diagrams
NOTE_FC, NOTE_EC = "#fff8e1", "#e0c36a"


def _actor(ax, x, y, label):
    """Hình người (actor UML) — đầu ở y, chân ở y-0.62."""
    ax.add_patch(matplotlib.patches.Circle((x, y), 0.1, fc="white", ec=INK, lw=1.2))
    ax.plot([x, x], [y - 0.1, y - 0.38], color=INK, lw=1.2)
    ax.plot([x - 0.18, x + 0.18], [y - 0.2, y - 0.2], color=INK, lw=1.2)
    ax.plot([x, x - 0.15], [y - 0.38, y - 0.6], color=INK, lw=1.2)
    ax.plot([x, x + 0.15], [y - 0.38, y - 0.6], color=INK, lw=1.2)
    ax.text(x, y - 0.72, label, ha="center", va="top", fontsize=8.5, fontweight="bold", color=INK)


def fig_sequence(name: str, participants: list, steps: list, gap: float = 2.55, row: float = 0.5,
                 widths: dict | None = None) -> None:
    """Sequence diagram kiểu UML.

    participants: [(key, nhãn, "actor" | "client" | "server" | "store")]
    steps: ("msg", src, dst, text) · ("reply", src, dst, text) · ("self", who, text) · ("note", who, text[, span_to])
           ("alt", điều kiện) · ("else", điều kiện) · ("opt", điều kiện) · ("loop", điều kiện) · ("end",) · ("gap",)
    Thông điệp được đánh số theo thứ tự.
    """
    xs = {k: 0.9 + i * gap for i, (k, *_ ) in enumerate(participants)}
    W = xs[participants[-1][0]] + 0.9 + (widths or {}).get("right", 1.3)
    H = 1.6 + len(steps) * row * 2.2      # rộng rãi; cắt lại theo nội dung ở cuối hàm
    fig, ax = plt.subplots(figsize=(W * 0.62, H * 0.62))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    top = H - 0.25
    style = {"client": ("white", INK2), "server": (SCRUB_WASH, SCRUB), "store": ("#f2f4f4", MUTED)}
    max_lines = max(label.count("\n") + 1 for _, label, kind in participants if kind != "actor")
    hh = 0.3 + 0.27 * max(max_lines, 2)
    for k, label, kind in participants:
        x = xs[k]
        if kind == "actor":
            _actor(ax, x, top - 0.12, label)
        else:
            fc, ec = style[kind]
            w = gap - 0.2
            ax.add_patch(FancyBboxPatch((x - w / 2, top - 0.05 - hh), w, hh, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc=fc, ec=ec, lw=1.3))
            ax.text(x, top - 0.05 - hh / 2, label, ha="center", va="center", fontsize=8.1, fontweight="bold",
                    color=INK, linespacing=1.15)
    y0 = top - 0.05 - hh - 0.3

    y = y0
    num = 0
    frames: list[list] = []          # [kind, y_top, [(y_else, cond)], cond]
    left, right = min(xs.values()) - 0.65, max(xs.values()) + 0.75 + (widths or {}).get("frame_right", 0.4)
    for s in steps:
        kind = s[0]
        if kind in ("msg", "reply"):
            _, a, b, text = s
            y -= row
            num += 1
            xa, xb = xs[a], xs[b]
            ax.add_patch(FancyArrowPatch((xa, y), (xb, y), arrowstyle="-|>" if kind == "msg" else "->",
                                         mutation_scale=11, color=INK if kind == "msg" else INK2, lw=1.1,
                                         linestyle="-" if kind == "msg" else (0, (4, 2.5))))
            ax.text((xa + xb) / 2, y + 0.07, f"{num}. {text}", ha="center", va="bottom", fontsize=7.4,
                    color=INK if kind == "msg" else INK2, bbox=dict(fc="white", ec="none", pad=0.4))
        elif kind == "self":
            _, a, text = s
            y -= row
            num += 1
            x = xs[a]
            ax.add_patch(FancyArrowPatch((x, y + 0.06), (x, y - row * 0.55), connectionstyle="bar,fraction=-0.55",
                                         arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.0))
            ax.text(x + 0.42, y - row * 0.25, f"{num}. {text}", ha="left", va="center", fontsize=7.4, color=INK,
                    linespacing=1.2, bbox=dict(fc="white", ec="none", pad=0.3))
            y -= row * 0.6
        elif kind == "note":
            who, text = s[1], s[2]
            span = s[3] if len(s) > 3 else None
            y -= row * 0.35
            x1 = xs[who] - 0.2
            x2 = (xs[span] + 0.2) if span else xs[who] + 2.2
            h = row * 1.05
            ax.add_patch(FancyBboxPatch((x1, y - h), x2 - x1, h, boxstyle="round,pad=0,rounding_size=0.05",
                                        fc=NOTE_FC, ec=NOTE_EC, lw=0.9, zorder=3))
            ax.text((x1 + x2) / 2, y - h / 2, text, ha="center", va="center", fontsize=7.2, color=INK2,
                    linespacing=1.2, zorder=4)
            y -= h + row * 0.2
        elif kind in ("alt", "opt", "loop"):
            y -= row * 0.45
            frames.append([kind, y, [], s[1]])
            y -= row * 0.3
        elif kind == "else":
            y -= row * 0.4
            frames[-1][2].append((y, s[1]))
            y -= row * 0.35
        elif kind == "end":
            y -= row * 0.35
            fk, ytop, elses, cond = frames.pop()
            depth = len(frames)
            l, r = left + depth * 0.12, right - depth * 0.12
            ax.add_patch(matplotlib.patches.Rectangle((l, y), r - l, ytop - y, fc="none", ec=INK2, lw=0.9, zorder=1))
            tag_w = 0.55
            ax.add_patch(matplotlib.patches.Polygon([(l, ytop), (l + tag_w, ytop), (l + tag_w, ytop - 0.18),
                                                     (l + tag_w - 0.1, ytop - 0.3), (l, ytop - 0.3)],
                                                    closed=True, fc="white", ec=INK2, lw=0.9, zorder=2))
            ax.text(l + 0.06, ytop - 0.15, fk, fontsize=7.5, fontweight="bold", va="center", color=INK, zorder=3)
            ax.text(l + tag_w + 0.1, ytop - 0.15, f"[{cond}]", fontsize=7.3, va="center", color=INK2, style="italic")
            for ye, c in elses:
                ax.plot([l, r], [ye, ye], color=INK2, lw=0.9, ls=(0, (5, 3)))
                ax.text(l + 0.1, ye - 0.15, f"[{c}]", fontsize=7.3, va="center", color=INK2, style="italic")
            y -= row * 0.15
        elif kind == "gap":
            y -= row * 0.35
    bottom = y - 0.35
    for k, *_ in participants:
        ax.plot([xs[k], xs[k]], [y0 + 0.15, bottom], color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=0)
    ax.set_ylim(bottom - 0.15, H)
    fig.set_size_inches(W * 0.62, (H - bottom + 0.15) * 0.62)
    save(fig, f"{name}.png")


def fig_sequences() -> None:
    fig_sequence("fig_seq_predict", [
        ("user", "User", "actor"),
        ("app", "Mobile / web\nclient", "client"),
        ("api", "API\n(main.py)", "server"),
        ("acc", "AccountStore\n(accounts.py)", "server"),
        ("clf", "SkinClassifier\n(inference.py)", "server"),
        ("log", "PredictionLog\n(monitoring.py)", "server"),
    ], [
        ("msg", "user", "app", "take or choose a photo"),
        ("self", "app", "crop to square,\ndownscale ≤ 1280 px"),
        ("msg", "app", "api", "POST /api/predict (image, Bearer token)"),
        ("msg", "api", "acc", "user_for_token(token)"),
        ("reply", "acc", "api", "user, or none if missing / expired"),
        ("alt", "file is not an image, > 10 MB or unreadable"),
        ("reply", "api", "app", "415 / 413 / 400 with a message"),
        ("else", "valid image"),
        ("msg", "api", "clf", "predict(bytes, gradcam, tta) — under a lock"),
        ("self", "clf", "EXIF orientation, quality checks,\nresize + crop + normalise, 3-view TTA,\nrisk level, uncertainty, Grad-CAM"),
        ("reply", "clf", "api", "probabilities, risk, warnings, images"),
        ("self", "api", "stamp model_version"),
        ("msg", "api", "log", "log(class, confidence, risk, flags, latency)"),
        ("note", "log", "no image and no user\nidentity in the log"),
        ("opt", "signed-in user"),
        ("msg", "api", "acc", "add_analysis(user, result)"),
        ("reply", "acc", "api", "history id"),
        ("end",),
        ("reply", "api", "app", "200 JSON: prediction, risk, warnings, Grad-CAM, model_version"),
        ("end",),
        ("msg", "app", "user", "result slip; history updated"),
    ])

    fig_sequence("fig_seq_auth", [
        ("user", "User", "actor"),
        ("app", "Mobile / web\nclient", "client"),
        ("sec", "Token storage\n(Keychain / Keystore;\nweb: localStorage)", "store"),
        ("api", "API\n(main.py)", "server"),
        ("acc", "AccountStore\n(accounts.py)", "server"),
        ("db", "SQLite\n(users, sessions,\nanalyses)", "store"),
    ], [
        ("msg", "user", "app", "enter user name and password"),
        ("msg", "app", "api", "POST /api/auth/login"),
        ("msg", "api", "acc", "login(username, password)"),
        ("msg", "acc", "db", "SELECT user"),
        ("self", "acc", "PBKDF2-SHA256 (200,000 rounds,\nown salt); constant-time compare"),
        ("alt", "password matches"),
        ("msg", "acc", "db", "INSERT session (SHA-256 of token, 30 days)"),
        ("reply", "acc", "api", "random 256-bit token, user"),
        ("reply", "api", "app", "200 {token, user}"),
        ("msg", "app", "sec", "save token"),
        ("else", "unknown user or wrong password"),
        ("reply", "api", "app", "401 'wrong user name or password' (same for both)"),
        ("end",),
        ("msg", "app", "api", "GET /api/history (Bearer token)"),
        ("msg", "api", "acc", "user_for_token → list_analyses(user_id)"),
        ("msg", "acc", "db", "SELECT … WHERE user_id = ? ORDER BY time"),
        ("reply", "api", "app", "summaries + thumbnails"),
        ("msg", "app", "user", "history grouped by day"),
        ("msg", "user", "app", "open one result"),
        ("msg", "app", "api", "GET /api/history/{id}"),
        ("alt", "item belongs to this user"),
        ("reply", "api", "app", "200 full result (Grad-CAM, model_version)"),
        ("else", "other user's item or deleted"),
        ("reply", "api", "app", "404"),
        ("end",),
        ("opt", "token expired"),
        ("reply", "api", "app", "401 → client signs out and shows the reason"),
        ("end",),
    ])

    fig_sequence("fig_seq_mlops", [
        ("op", "Operator", "actor"),
        ("cli", "Registry CLI\n(model_registry.py)", "client"),
        ("reg", "models/\nregistry.json", "store"),
        ("api", "API server\n(start-up)", "server"),
        ("clf", "SkinClassifier", "server"),
        ("log", "PredictionLog\n(SQLite)", "store"),
    ], [
        ("msg", "op", "cli", "register <run> --version v"),
        ("self", "cli", "SHA-256 of best.pt, test + external metrics,\nreference class distribution (test set)"),
        ("msg", "cli", "reg", "append entry (stage = staging)"),
        ("msg", "op", "cli", "promote v"),
        ("msg", "cli", "reg", "v → production; previous → archived"),
        ("msg", "op", "api", "restart (docker compose restart api / run script)"),
        ("msg", "api", "reg", "resolve(): production or MODEL_VERSION"),
        ("reply", "reg", "api", "checkpoint path, expected SHA-256"),
        ("self", "api", "recompute SHA-256 of checkpoint"),
        ("alt", "checksum differs"),
        ("self", "api", "refuse to start (RegistryError)"),
        ("else", "checksum matches"),
        ("msg", "api", "clf", "load checkpoint (architecture, classes, input size)"),
        ("reply", "clf", "api", "ready — /api/health reports version v"),
        ("end",),
        ("note", "api", "every prediction: result stamped with v,\none row written to PredictionLog", "log"),
        ("msg", "op", "api", "GET /api/monitoring?days=30 (operator token)"),
        ("msg", "api", "log", "summary(v, reference, 30 days)"),
        ("self", "log", "daily class shares, confidence,\nuncertain rate; PSI vs reference"),
        ("reply", "log", "api", "statistics + drift status"),
        ("reply", "api", "op", "stable / watch / alert / insufficient data"),
    ])


# ============================================================== UML: component + deployment diagrams
def _comp(ax, x, y, w, h, title, lines=(), fc="white", ec=INK2, stereo=None, fs=8.6):
    """Thành phần UML: hộp + biểu tượng component ở góc phải trên."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=1.1, zorder=2))
    ix, iy = x + w - 0.36, y + h - 0.32
    ax.add_patch(matplotlib.patches.Rectangle((ix, iy), 0.24, 0.2, fc="white", ec=ec, lw=0.8, zorder=3))
    for dy in (0.04, 0.12):
        ax.add_patch(matplotlib.patches.Rectangle((ix - 0.05, iy + dy), 0.1, 0.05, fc="white", ec=ec, lw=0.7, zorder=4))
    ty = y + h - 0.14
    if stereo:
        ax.text(x + w / 2 - 0.15, ty, f"«{stereo}»", ha="center", va="top", fontsize=6.8, color=MUTED, zorder=3)
        ty -= 0.2
    ax.text(x + w / 2 - 0.15, ty, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=INK, zorder=3)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, ty - 0.27 - i * 0.21, ln, ha="center", va="top", fontsize=7, color=INK2, zorder=3)


def _frame(ax, x, y, w, h, title, ec=INK2, fc="none", ls="-", stereo=None, fs=8.6):
    """Khung gói / hệ thống con có thẻ tên ở góc trái trên."""
    ax.add_patch(matplotlib.patches.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.2, ls=ls, zorder=0.5))
    label = (f"«{stereo}» " if stereo else "") + title
    ax.text(x + 0.12, y + h - 0.1, label, ha="left", va="top", fontsize=fs, fontweight="bold", color=INK, zorder=3)


def _store(ax, x, y, w, h, title, lines=()):
    """Kho dữ liệu dạng trụ."""
    e = 0.16
    ax.add_patch(matplotlib.patches.Rectangle((x, y + e / 2), w, h - e, fc="#f2f4f4", ec="none", zorder=2))
    ax.add_patch(matplotlib.patches.Ellipse((x + w / 2, y + e / 2), w, e, fc="#f2f4f4", ec=MUTED, lw=1, zorder=2))
    ax.plot([x, x], [y + e / 2, y + h - e / 2], color=MUTED, lw=1, zorder=2.5)
    ax.plot([x + w, x + w], [y + e / 2, y + h - e / 2], color=MUTED, lw=1, zorder=2.5)
    ax.add_patch(matplotlib.patches.Rectangle((x, y + e / 2), w, 0.001, fc="#f2f4f4", ec="none", zorder=2.2))
    ax.add_patch(matplotlib.patches.Ellipse((x + w / 2, y + h - e / 2), w, e, fc="#f2f4f4", ec=MUTED, lw=1, zorder=3))
    ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=7.8, fontweight="bold", color=INK, zorder=4)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.47 - i * 0.2, ln, ha="center", va="top", fontsize=6.8, color=INK2, zorder=4)


def _dep(ax, pts, text=None, ls=(0, (4, 2.5)), color=INK2, tpos=0.5, tdx=0.0, tdy=0.07, ha="center", style="-|>"):
    """Đường phụ thuộc (gấp khúc) với mũi tên ở cuối."""
    xs_, ys_ = zip(*pts)
    ax.plot(xs_[:-1] + (xs_[-1],), ys_, color=color, lw=1.0, ls=ls, zorder=1.5)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle=style, mutation_scale=10, color=color, lw=1.0, ls=ls,
                                 zorder=1.6))
    if text:
        i = min(int(tpos * (len(pts) - 1)), len(pts) - 2)
        mx, my = (pts[i][0] + pts[i + 1][0]) / 2 + tdx, (pts[i][1] + pts[i + 1][1]) / 2 + tdy
        ax.text(mx, my, text, ha=ha, va="bottom", fontsize=6.9, color=INK2, zorder=4,
                bbox=dict(fc="white", ec="none", pad=0.3))


def fig_component() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 9.6))
    ax.set_xlim(0, 17.8); ax.set_ylim(0, 12.6); ax.axis("off")

    # --- clients
    _frame(ax, 0.2, 6.75, 4.6, 5.65, "Mobile application", stereo="Expo / React Native", fs=7.8)
    _comp(ax, 0.45, 10.35, 4.1, 1.35, "Screens (Expo Router)", ["login · history (home) · analyse", "result · about · guide · settings"])
    _comp(ax, 0.45, 8.85, 1.95, 1.25, "Store", ["session, history", "(store.tsx)"], fs=8)
    _comp(ax, 2.6, 8.85, 1.95, 1.25, "Capture", ["crop, ≤ 1280 px", "(capture.ts)"], fs=8)
    _comp(ax, 0.45, 7.0, 4.1, 1.55, "API client (api.ts)", ["fetch + expo-file-system upload", "token: Keychain / Keystore", "(expo-secure-store)"])

    _frame(ax, 0.2, 1.95, 4.6, 4.5, "Web application", stereo="React + Vite", fs=7.8)
    _comp(ax, 0.45, 4.6, 4.1, 1.3, "Pages (hash router)", ["login · history · check · result", "account · guide · about"])
    _comp(ax, 0.45, 3.45, 4.1, 0.95, "Store (store.tsx)", ["session in localStorage, history"])
    _comp(ax, 0.45, 2.2, 4.1, 1.05, "API client (api.ts)", ["fetch, same JSON types as mobile"])

    # --- server
    _frame(ax, 6.25, 2.05, 7.0, 10.35, "DermaCheck API server", fc=SCRUB_WASH, ec=SCRUB, stereo="FastAPI · uvicorn")
    _comp(ax, 6.55, 10.05, 6.4, 1.6, "HTTP routes + validation (main.py)",
          ["/api/predict · /api/model · /api/models · /api/health", "/api/auth/* · /api/history · /api/monitoring",
           "type / size checks · error codes · CORS · Grad-CAM lock"])
    L, R, cw = 6.55, 10.1, 2.85
    _comp(ax, L, 8.25, cw, 1.4, "Static files", ["compiled web app", "served at /"])
    _comp(ax, R, 8.25, cw, 1.4, "Registry resolver", ["registry.py: choose", "version, verify SHA-256"])
    _comp(ax, L, 6.1, cw, 1.75, "Auth dependency", ["optional_user /", "current_user: Bearer", "token → user; 401 / 403"])
    _comp(ax, R, 6.1, cw, 1.75, "SkinClassifier", ["inference.py: EXIF, quality,", "preprocess, model + TTA,", "risk, uncertainty, Grad-CAM"])
    _comp(ax, L, 3.95, cw, 1.75, "AccountStore", ["accounts.py: users,", "sessions, history (≤ 200),", "PBKDF2, hashed tokens"])
    _comp(ax, R, 3.95, cw, 1.75, "PredictionLog", ["monitoring.py: log each", "prediction, daily stats,", "PSI drift vs reference"])
    # interface lollipop on the server's left edge
    ix, iy = 6.25, 10.85
    ax.add_patch(matplotlib.patches.Circle((ix - 0.32, iy), 0.13, fc="white", ec=INK, lw=1.2, zorder=4))
    ax.plot([ix - 0.19, ix], [iy, iy], color=INK, lw=1.2, zorder=4)
    ax.text((4.8 + ix) / 2, iy + 0.22, "REST / JSON", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=INK)
    _dep(ax, [(4.55, 7.8), (5.0, 7.8), (5.0, iy - 0.05), (ix - 0.45, iy - 0.05)], ls="-", color=INK)
    _dep(ax, [(4.55, 2.75), (5.1, 2.75), (5.1, iy - 0.2), (ix - 0.45, iy - 0.2)], ls="-", color=INK)
    ax.text(5.17, 5.0, "HTTP\n(LAN)", fontsize=6.8, color=INK2, ha="left")
    # inside the server: routes call the other components through one vertical bus
    bx = (L + cw + R) / 2
    ax.plot([bx, bx], [10.05, 4.8], color=INK2, lw=1.0, zorder=1.5)
    for (x2, y2) in ((L + cw, 8.95), (L + cw, 7.0), (R, 7.0), (R, 4.8)):
        _dep(ax, [(bx, y2), (x2, y2)], ls="-")
    _dep(ax, [(L + cw / 2, 6.1), (L + cw / 2, 5.7)], ls="-")
    _dep(ax, [(R + cw / 2, 8.25), (R + cw / 2, 7.85)], "provides spec", tdx=0.6, tdy=-0.12)
    ax.text(bx + 0.06, 9.75, "calls", fontsize=6.8, color=INK2, rotation=90, va="top")

    # --- data stores (right)
    sx, sw = 14.35, 3.25
    _store(ax, sx, 9.4, sw, 1.4, "models/registry.json", ["versions, stage, SHA-256,", "metrics, reference distribution"])
    _store(ax, sx, 7.4, sw, 1.4, "runs/<run>/best.pt", ["weights + architecture,", "classes, input size"])
    _store(ax, sx, 5.6, sw, 1.3, "results_fitz3/<run>.json", ["accuracy by skin type,", "DDI / PAD by skin group"])
    _store(ax, sx, 2.6, sw, 2.3, "dermacheck.db (SQLite)", ["users · sessions", "analyses (history)", "predictions (monitoring log:", "no image, no user)"])
    _dep(ax, [(R + cw, 9.25), (13.8, 9.25), (13.8, 10.1), (sx, 10.1)], "reads")
    _dep(ax, [(R + cw, 8.55), (sx, 8.1)], "hashes", tdx=0.15)
    _dep(ax, [(R + cw, 7.3), (sx, 7.85)], "loads", tdx=0.1)
    _dep(ax, [(R + cw, 6.5), (sx, 6.25)], "reads", tdx=0.15)
    _dep(ax, [(R + cw, 4.3), (sx, 4.3)], "INSERT /\nSELECT", tdx=0.15, tdy=0.1)
    _dep(ax, [(L + cw / 2, 3.95), (L + cw / 2, 3.2), (sx, 3.2)], "INSERT / SELECT", tpos=0.75)

    # --- offline / operator tools
    _frame(ax, 0.2, 0.1, 17.4, 1.6, "Offline and operator tools", ls=(0, (5, 3)), stereo="scripts")
    tw = 4.05
    tools = [("model_registry.py", ["register · promote · verify", "→ registry.json"]),
             ("monitor_report.py", ["drift report (Markdown)", "← dermacheck.db"]),
             ("log_runs_mlflow.py", ["runs/ → MLflow server", "(tracking + model registry)"]),
             ("Training scripts", ["train.py, evaluate_external.py", "(training PC) → best.pt, eval. JSON"])]
    for i, (t, ln) in enumerate(tools):
        _comp(ax, 0.45 + i * (tw + 0.22), 0.2, tw, 1.15, t, ln, fc="white", ec=MUTED, fs=8.2)
    save(fig, "fig_component.png")


def _node(ax, x, y, w, h, title, stereo, fc="white", ec=INK2, d=0.22):
    """Nút triển khai UML (hộp 3D)."""
    ax.add_patch(matplotlib.patches.Polygon([(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d), (x + w, y + h)],
                                            closed=True, fc=GRID, ec=ec, lw=1.1, zorder=0.6))
    ax.add_patch(matplotlib.patches.Polygon([(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d), (x + w, y + h)],
                                            closed=True, fc=GRID, ec=ec, lw=1.1, zorder=0.6))
    ax.add_patch(matplotlib.patches.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.2, zorder=0.7))
    ax.text(x + 0.14, y + h - 0.12, f"«{stereo}»", ha="left", va="top", fontsize=6.9, color=MUTED, zorder=3)
    ax.text(x + 0.14, y + h - 0.33, title, ha="left", va="top", fontsize=8.6, fontweight="bold", color=INK, zorder=3)


def _artifact(ax, x, y, w, h, title, lines=(), stereo="artifact", fc="white", ec=INK2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=1.0, zorder=2))
    # biểu tượng tài liệu gập góc
    ix, iy = x + w - 0.3, y + h - 0.3
    ax.add_patch(matplotlib.patches.Polygon([(ix, iy), (ix + 0.13, iy), (ix + 0.18, iy + 0.05), (ix + 0.18, iy + 0.2),
                                             (ix, iy + 0.2)], closed=True, fc="white", ec=ec, lw=0.7, zorder=3))
    ax.text(x + 0.12, y + h - 0.1, f"«{stereo}»", ha="left", va="top", fontsize=6.4, color=MUTED, zorder=3)
    ax.text(x + 0.12, y + h - 0.29, title, ha="left", va="top", fontsize=7.8, fontweight="bold", color=INK, zorder=3)
    for i, ln in enumerate(lines):
        ax.text(x + 0.12, y + h - 0.52 - i * 0.19, ln, ha="left", va="top", fontsize=6.7, color=INK2, zorder=3)


def fig_deployment() -> None:
    fig, ax = plt.subplots(figsize=(13.8, 7.0))
    ax.set_xlim(0, 18.4); ax.set_ylim(2.15, 11.0); ax.axis("off")
    M = 6.1                                   # mép trái của máy Mac

    # smartphone + browser
    _node(ax, 0.2, 6.6, 4.1, 3.8, "Smartphone (iOS / Android)", "device")
    _node(ax, 0.45, 6.85, 3.6, 2.6, "iOS (native app)", "execution environment", fc="#fafbfb")
    _artifact(ax, 0.65, 7.05, 3.2, 1.5, "DermaCheck mobile", ["release build, bundle embedded", "(Expo SDK 58), via SideStore;", "token in Keychain"])
    _node(ax, 0.2, 2.6, 4.1, 3.4, "Any computer or phone", "device")
    _node(ax, 0.45, 2.85, 3.6, 2.35, "Web browser", "execution environment", fc="#fafbfb")
    _artifact(ax, 0.65, 3.05, 3.2, 1.45, "DermaCheck web", ["React single-page app, loaded", "from the server; token in", "localStorage"])

    # development Mac
    _node(ax, M, 2.6, 7.6, 7.8, "Development laptop (Apple silicon, macOS)", "device", fc="white", ec=SCRUB)
    _node(ax, M + 0.25, 5.75, 3.4, 3.75, "Python 3.13 virtual env", "execution environment", fc=SCRUB_WASH, ec=SCRUB)
    _artifact(ax, M + 0.45, 7.35, 3.0, 1.35, "uvicorn app.server", ["native mode, Apple MPS, :8000", "(app/run_server_mac.sh)"], stereo="process")
    _artifact(ax, M + 0.45, 5.95, 3.0, 1.15, "Metro bundler", ["Expo dev server, :8081", "(development only)"], stereo="process")
    _artifact(ax, M + 0.25, 3.25, 3.4, 2.2, "project files", ["runs/<run>/best.pt", "models/registry.json", "reports/results_fitz3/*.json",
                                                              "app/server/data/dermacheck.db", "mlops/ (mlflow.db, artifacts)"], stereo="artifact")
    _node(ax, M + 3.9, 3.0, 3.45, 6.5, "Podman VM (Linux arm64)", "execution environment", fc=SCRUB_WASH, ec=SCRUB)
    _artifact(ax, M + 4.1, 6.9, 3.05, 1.8, "dermacheck-api:1.1.0", ["uvicorn + PyTorch CPU, :8000", "web build included", "non-root · /api/health check"], stereo="container")
    _artifact(ax, M + 4.1, 5.35, 3.05, 1.25, "mlflow:v3.17.2", ["tracking UI + model registry", ":5001 (profile mlops)"], stereo="container")
    _artifact(ax, M + 4.1, 3.2, 3.05, 1.85, "volumes", ["runs/, models/ (read-only)", "dermacheck-data (SQLite)", "mlops/ (MLflow store)"], stereo="storage")
    ax.text(M + 0.25, 2.8, "Port 8000 is served either natively (fast, MPS) or by the container (portable, CPU).",
            fontsize=7, color=INK2, style="italic")

    # training workstation
    T = M + 8.55
    _node(ax, T, 3.6, 3.5, 5.6, "Training workstation", "device", fc="white")
    ax.text(T + 0.14, 8.55, "Ubuntu 26.04 · RTX 4060 8 GB", fontsize=7, color=INK2)
    _node(ax, T + 0.2, 3.85, 3.1, 4.45, "Python venv, CUDA 13", "execution environment", fc="#fafbfb")
    _artifact(ax, T + 0.35, 5.9, 2.8, 1.5, "training scripts", ["train.py,", "evaluate_external.py", "PyTorch 2.13 + timm"])
    _artifact(ax, T + 0.35, 4.05, 2.8, 1.6, "datasets", ["Fitzpatrick17k(-C), DDI,", "PAD-UFES-20 — images", "never leave this machine"])

    # communication paths (two-way)
    def path(p, text, tdx=0.0, tdy=0.07, ls="-"):
        _dep(ax, p, text, ls=ls, color=INK, tdx=tdx, tdy=tdy, style="<|-|>")
    path([(4.3, 8.9), (M, 8.9)], "HTTP :8000\nWi-Fi LAN", tdy=0.1)
    path([(4.3, 7.3), (M + 0.25, 7.3)], ":8081 Metro\n(Expo Go, dev)", tdy=0.1, ls=(0, (4, 2.5)))
    path([(4.3, 4.3), (M, 4.3)], "HTTP :8000", tdy=0.1)
    path([(T, 6.4), (M + 7.6, 6.4)], "rsync over\nSSH: runs/,\nresults", tdy=0.12)
    save(fig, "fig_deployment.png")


# ============================================================== Data flow diagrams (Gane–Sarson)
def _entity(ax, x, y, w, h, title, sub=None):
    """Thực thể bên ngoài: hộp có bóng."""
    ax.add_patch(matplotlib.patches.Rectangle((x + 0.09, y - 0.09), w, h, fc=MUTED, ec="none", zorder=1.8))
    ax.add_patch(matplotlib.patches.Rectangle((x, y), w, h, fc="#eef1f1", ec=INK, lw=1.3, zorder=2))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), title, ha="center", va="center", fontsize=8.8,
            fontweight="bold", color=INK, zorder=3)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.22, sub, ha="center", va="center", fontsize=6.9, color=INK2, zorder=3,
                linespacing=1.15)


def _proc(ax, x, y, w, h, num, title, lines=(), fc="white", ec=SCRUB):
    """Process: hộp bo góc, dải số ở trên."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.14", fc=fc, ec=ec, lw=1.3, zorder=2))
    ax.plot([x, x + w], [y + h - 0.32, y + h - 0.32], color=ec, lw=0.9, zorder=3)
    ax.text(x + w / 2, y + h - 0.16, num, ha="center", va="center", fontsize=7.6, fontweight="bold", color=ec, zorder=3)
    ax.text(x + w / 2, y + h - 0.45, title, ha="center", va="top", fontsize=8.1, fontweight="bold", color=INK,
            zorder=3, linespacing=1.1)
    nt = title.count("\n") + 1
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.47 - 0.24 * nt - i * 0.19, ln, ha="center", va="top", fontsize=6.7,
                color=INK2, zorder=3)


def _dstore(ax, x, y, w, h, sid, title):
    """Kho dữ liệu: hình chữ nhật hở bên phải, ô mã ở bên trái."""
    ax.add_patch(matplotlib.patches.Rectangle((x, y), w, h, fc="#f6f7f7", ec="none", zorder=1.9))
    ax.plot([x + w, x, x, x + w], [y + h, y + h, y, y], color=INK2, lw=1.2, zorder=2)
    ax.plot([x + 0.55, x + 0.55], [y, y + h], color=INK2, lw=1.0, zorder=2)
    ax.text(x + 0.275, y + h / 2, sid, ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK, zorder=3)
    ax.text(x + 0.67, y + h / 2, title, ha="left", va="center", fontsize=7.5, color=INK, zorder=3, linespacing=1.1)


def _flow(ax, pts, text=None, tpos=0, tdx=0.0, tdy=0.06, ha="center", va="bottom", both=False, color=INK):
    xs_, ys_ = zip(*pts)
    ax.plot(xs_, ys_, color=color, lw=1.05, zorder=1.5, solid_joinstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=10, color=color, lw=1.05, zorder=1.6))
    if both:
        ax.add_patch(FancyArrowPatch(pts[1], pts[0], arrowstyle="-|>", mutation_scale=10, color=color, lw=1.05, zorder=1.6))
    if text:
        i = min(tpos, len(pts) - 2)
        mx, my = (pts[i][0] + pts[i + 1][0]) / 2 + tdx, (pts[i][1] + pts[i + 1][1]) / 2 + tdy
        ax.text(mx, my, text, ha=ha, va=va, fontsize=6.8, color=INK2, zorder=4, linespacing=1.15,
                bbox=dict(fc="white", ec="none", pad=0.25))


def fig_dfd_context() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 4.3))
    ax.set_xlim(0, 17.6); ax.set_ylim(0, 6.0); ax.axis("off"); ax.set_aspect("equal")
    cx, cy, r = 8.8, 3.55, 1.6
    _entity(ax, 0.3, 2.9, 2.7, 1.3, "User", "patient or member\nof the public")
    _entity(ax, 14.6, 2.9, 2.7, 1.3, "Operator", "developer / maintainer")
    _entity(ax, cx - 1.35, 0.15, 2.7, 1.2, "Public datasets", "Fitzpatrick17k-C · DDI ·\nPAD-UFES-20")
    ax.add_patch(matplotlib.patches.Circle((cx, cy), r, fc=SCRUB_WASH, ec=SCRUB, lw=1.6, zorder=2))
    ax.text(cx, cy + 0.85, "0", ha="center", fontsize=9, fontweight="bold", color=SCRUB, zorder=3)
    ax.text(cx, cy, "DermaCheck\nsystem", ha="center", va="center", fontsize=11, fontweight="bold", color=INK, zorder=3,
            linespacing=1.15)
    dx = (r ** 2 - 0.5 ** 2) ** 0.5
    _flow(ax, [(3.0, cy + 0.5), (cx - dx, cy + 0.5)], "photograph · user name, password\nhistory requests (open, delete)")
    _flow(ax, [(cx - dx, cy - 0.5), (3.0, cy - 0.5)],
          "assessment: category, probabilities, risk,\nGrad-CAM, warnings, model version\nsession token · history · model information",
          va="top", tdy=-0.08)
    _flow(ax, [(14.6, cy + 0.5), (cx + dx, cy + 0.5)], "register / promote model version\nmonitoring, run-comparison requests")
    _flow(ax, [(cx + dx, cy - 0.5), (14.6, cy - 0.5)], "drift report · registry listing\nrun comparison (MLflow)", va="top", tdy=-0.08)
    _flow(ax, [(cx, 1.35), (cx, cy - r)], "clinical images, labels, skin type\n(training and testing)", tdx=0.2, ha="left",
          va="center", tdy=0.0)
    save(fig, "fig_dfd_context.png")


def fig_dfd_level1() -> None:
    fig, ax = plt.subplots(figsize=(14.2, 9.6))
    ax.set_xlim(-0.1, 19.7); ax.set_ylim(-0.75, 12.6); ax.axis("off")
    PW, PH = 2.9, 1.4
    # band labels
    ax.add_patch(matplotlib.patches.Rectangle((-0.05, 5.2), 19.7, 7.35, fc="#f7faf9", ec="none", zorder=0))
    ax.text(19.55, 12.4, "online — user requests", ha="right", va="top", fontsize=7.5, color=MUTED, style="italic")
    ax.text(19.55, 5.0, "operations and offline training", ha="right", va="top", fontsize=7.5, color=MUTED, style="italic")

    # external entities
    _entity(ax, 0.3, 8.2, 2.2, 1.3, "User")
    _entity(ax, 0.3, 0.3, 2.2, 1.3, "Operator")
    _entity(ax, 0.3, 2.9, 2.2, 1.35, "Public datasets", "Fitz17k-C · DDI · PAD")
    # processes — online
    _proc(ax, 3.4, 10.6, PW, PH, "1.0", "Authenticate", ["register · sign in · sign out"])
    _proc(ax, 3.4, 8.2, PW, PH, "2.0", "Capture and\nprepare image", ["crop, ≤ 1280 px (client)"])
    _proc(ax, 7.6, 8.2, PW, PH, "3.0", "Validate and\nclassify image", ["checks · model + TTA · Grad-CAM"])
    _proc(ax, 11.8, 8.2, PW, PH, "4.0", "Record and\nreturn result", ["stamp model version"])
    _proc(ax, 11.8, 5.6, PW, PH, "5.0", "Browse history,\nmodel information", ["list · open · delete"])
    # processes — operations
    _proc(ax, 3.4, 2.9, PW, PH, "8.0", "Train and\nevaluate models", ["offline, training PC"], ec=MUTED)
    _proc(ax, 3.4, 0.3, PW, PH, "6.0", "Manage model\nversions", ["register · promote · verify"])
    _proc(ax, 11.8, 2.9, PW, PH, "7.0", "Monitor drift", ["daily statistics · PSI"])
    _proc(ax, 7.6, 0.3, PW, PH, "9.0", "Track\nexperiments", ["MLflow import, UI"])
    # data stores
    SW, SH = 2.9, 0.58
    _dstore(ax, 7.6, 11.0, SW, SH, "D1", "Users and sessions")
    _dstore(ax, 15.9, 7.9, SW, SH, "D2", "Analyses (history)")
    _dstore(ax, 15.9, 9.6, SW, SH, "D3", "Prediction log\n(no image, no user)")
    _dstore(ax, 7.6, 3.3, 3.6, SH, "D4", "Model store: registry,\ncheckpoints, evaluation")
    _dstore(ax, 11.8, 0.7, SW, SH, "D5", "MLflow tracking store")

    # --- online flows
    _flow(ax, [(1.0, 9.5), (1.0, 11.45), (3.4, 11.45)], "user name, password", tpos=1, tdy=0.05)
    _flow(ax, [(3.4, 10.9), (1.8, 10.9), (1.8, 9.5)], "token or error", tpos=0, tdy=-0.3)
    _flow(ax, [(6.3, 11.29), (7.6, 11.29)], "account,\ntoken hash", both=True, tdy=0.08)
    _flow(ax, [(2.5, 8.55), (3.4, 8.55)], "photo", tdy=0.04)
    _flow(ax, [(6.3, 8.9), (7.6, 8.9)], "image,\ntoken", tdy=0.05)
    _flow(ax, [(9.05, 11.0), (9.05, 9.6)], "user for token", tdx=0.12, ha="left", va="center", tdy=0.38)
    _flow(ax, [(10.5, 8.9), (11.8, 8.9)], "result", tdy=0.05)
    _flow(ax, [(13.6, 9.6), (13.6, 10.3), (3.0, 10.3), (3.0, 9.25), (2.5, 9.25)],
          "assessment: category, probabilities, risk, Grad-CAM, warnings, model version", tpos=1, tdy=0.05)
    _flow(ax, [(14.7, 9.35), (15.4, 9.35), (15.4, 9.89), (15.9, 9.89)], "prediction\nrecord", tpos=1, tdx=-0.05,
          tdy=0.12)
    _flow(ax, [(14.7, 8.3), (15.9, 8.3)], "result\n(signed in)", tdy=0.07)
    _flow(ax, [(15.9, 8.0), (15.4, 8.0), (15.4, 6.6), (14.7, 6.6)], "history\nread / delete", tpos=1, tdx=0.12, ha="left",
          va="center", tdy=0.0, both=True)
    _flow(ax, [(11.8, 6.3), (1.4, 6.3), (1.4, 8.2)], "history requests  ⇄  history, model information",
          tpos=0, tdx=-2.0, tdy=0.05, both=True)
    _flow(ax, [(8.4, 3.88), (8.4, 8.2)], "production model\n(SHA-256 checked)", tdx=0.12, ha="left", va="center", tdy=1.2)
    _flow(ax, [(11.0, 3.88), (11.0, 5.0), (12.5, 5.0), (12.5, 5.6)], "metrics by\nskin type", tpos=1, tdy=0.05)

    # --- operations flows
    _flow(ax, [(2.5, 3.6), (3.4, 3.6)], "images,\nlabels", tdy=0.05)
    _flow(ax, [(6.3, 3.65), (7.6, 3.65)], "checkpoints,\nlogs, results", tdy=0.07)
    _flow(ax, [(2.5, 1.0), (3.4, 1.0)], "register,\npromote", tdy=0.05)
    _flow(ax, [(6.3, 1.0), (7.0, 1.0), (7.0, 3.42), (7.6, 3.42)], "entry, stage /\ncheckpoint hash", tpos=1, tdx=-0.1,
          ha="right", va="center", tdy=0.0, both=True)
    _flow(ax, [(9.05, 3.3), (9.05, 1.7)], "configs, logs,\nmetrics", tdx=0.12, ha="left", va="center", tdy=0.0)
    _flow(ax, [(10.5, 0.99), (11.8, 0.99)], "runs", tdy=0.05)
    _flow(ax, [(8.6, 0.3), (8.6, 0.0), (1.4, 0.0), (1.4, 0.3)], "run comparison", tpos=1, tdy=0.04)
    _flow(ax, [(11.2, 3.6), (11.8, 3.6)], "reference\ndistribution", tdy=-0.38, va="top", tdx=0.0)
    _flow(ax, [(18.8, 9.89), (19.2, 9.89), (19.2, 3.6), (14.7, 3.6)], "prediction records", tpos=2, tdy=0.05)
    _flow(ax, [(14.7, 3.2), (15.3, 3.2), (15.3, -0.4), (0.8, -0.4), (0.8, 0.3)], "drift report: stable / watch / alert",
          tpos=2, tdy=0.05)
    save(fig, "fig_dfd_level1.png")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("data", "all"):
        fig_distribution(); fig_examples()
    if what in ("diagrams", "all"):
        fig_pipeline(); fig_convnext(); fig_architecture(); fig_component(); fig_deployment(); fig_sequences()
        fig_dfd_context(); fig_dfd_level1()
    if what in ("results", "all"):
        for prefix in ("fitz3", "fitz3n"):
            fig_curves(prefix)
        best = sys.argv[2] if len(sys.argv) > 2 else "fitz3_convnext_tiny"
        fig_confusion(best); fig_roc(best)
        for prefix in ("fitz3", "fitz3n"):
            for ds in ("ddi", "pad"):
                fig_external_by_tone(prefix, ds)
        base = best.split("_", 1)[1]
        fig_tone_accuracy([f"fitz3_{base}", f"fitz3n_{base}"],
                          [f"{MODEL_NAME[base]} (balanced)", f"{MODEL_NAME[base]} (natural)"])
