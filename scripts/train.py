#!/usr/bin/env python3
"""Train một backbone trên Fitzpatrick17k-C (3 lớp) — tối ưu RTX 4060 (8 GB).

  python scripts/train.py --config configs/fitz3_convnext_tiny.yaml

Recipe: progressive fine-tuning (3 pha) + focal loss + weighted sampling +
mixup + AMP + gradient accumulation + EMA + TTA lúc test.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinclf.config import Config
from skinclf.data import build_loaders, class_weights, fine_label_map
from skinclf.engine import build_scheduler, evaluate, train_one_epoch
from skinclf.experiments import ExpModel, exp_cfg, is_active
from skinclf.losses import LogitAdjustedLoss, build_criterion, set_class_weight
from skinclf.metrics import report_text
from skinclf.model import build_param_groups, create_model, set_unfreeze
from skinclf.utils import (
    CSVLogger, count_params, env_info, get_device, load_json,
    save_checkpoint, save_json, set_seed,
)


def build_ema(model):
    try:
        from timm.utils import ModelEmaV3 as EMA
    except ImportError:
        from timm.utils import ModelEmaV2 as EMA
    return EMA


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", type=Path, default=None, help="override output.dir")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    out_dir = Path(args.output or cfg.output["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed, cfg.deterministic)
    device = get_device()
    print("[env]", env_info())
    print("[device]", device)
    if device.type != "cuda":
        print("⚠️  Không có CUDA — train thật cần chạy trên máy RTX 4060 (Linux).")

    # ----- classes -----
    meta = load_json(cfg.data["classes_json"])
    class_names = meta["classes"]
    num_classes = len(class_names)
    print(f"[data] {num_classes} lớp")

    # ----- thí nghiệm (mặc định tắt) -----
    exp_on, ex = is_active(cfg), exp_cfg(cfg)
    fine_classes, fine_to_coarse = (None, None)
    if ex["fine_labels"]:
        fine_classes, fine_to_coarse = fine_label_map(Path(cfg.data["splits_dir"]) / "train.csv")
        print(f"[exp] nhãn chi tiết: {len(fine_classes)} bệnh → gộp về {num_classes} nhóm")
        if cfg.loss.get("class_weight", "none") != "none":
            raise ValueError("fine_labels chưa hỗ trợ class_weight")
    if ex["supcon"] and cfg.mixup.get("enabled"):
        raise ValueError("supcon cần nhãn cứng — tắt mixup (mixup.enabled: false)")
    if exp_on:
        print(f"[exp] {ex}")

    # ----- data -----
    train_loader, val_loader, test_loader, train_labels = build_loaders(
        cfg, num_classes, meta=exp_on, fine_classes=fine_classes)
    steps_per_epoch = max(len(train_loader) // cfg.train["grad_accum"], 1)

    # ----- model -----
    head_classes = len(fine_classes) if fine_classes else num_classes
    model = create_model(cfg, head_classes)
    if exp_on:
        model = ExpModel(model, fine_to_coarse, num_classes,
                         tone_head=ex["tone_confusion"] > 0, proj_head=ex["supcon"] > 0)
    model = model.to(device)
    if cfg.train.get("channels_last"):
        model = model.to(memory_format=torch.channels_last)
    total, _ = count_params(model)
    print(f"[model] {cfg.model['name']}  params={total/1e6:.1f}M")

    channels_last = bool(cfg.train.get("channels_last"))

    # ----- loss -----
    cw = class_weights(train_labels, num_classes, cfg.loss.get("class_weight", "none"),
                       beta=float(cfg.loss.get("class_weight_beta", 0.999)))
    if cw is not None:
        cw = cw.to(device)
        print(f"[loss] trọng số lớp {cfg.loss['class_weight']}: {[round(float(v), 3) for v in cw]}")
    drw_start = int(cfg.loss.get("drw_start_epoch", 0) or 0)  # Deferred Re-Weighting: chỉ dùng trọng số từ epoch này
    if drw_start and cw is None:
        raise ValueError("drw_start_epoch cần class_weight khác none")
    criterion = build_criterion(cfg, None if drw_start else cw).to(device)
    tau = float(cfg.loss.get("logit_adjust_tau", 0.0) or 0.0)
    if tau > 0:
        if fine_classes:
            import pandas as pd
            diag = pd.read_csv(Path(cfg.data["splits_dir"]) / "train.csv")["diag"]
            counts = diag.map({d: i for i, d in enumerate(fine_classes)}).value_counts().reindex(
                range(head_classes), fill_value=0).to_numpy()
        else:
            counts = np.bincount(train_labels, minlength=num_classes)
        prior = torch.as_tensor(counts / counts.sum(), dtype=torch.float32)
        criterion = LogitAdjustedLoss(criterion, prior, tau).to(device)
        print(f"[loss] logit adjustment τ={tau}, prior={[round(float(p), 3) for p in prior[:5]]}…")
    swa_start = int(cfg.train.get("swa_start_epoch", 0) or 0)  # SWA (Izmailov 2018): trung bình trọng số từ epoch này
    swa_state, swa_n = None, 0

    # ----- mixup -----
    mixup_fn = None
    if cfg.mixup.get("enabled"):
        from timm.data import Mixup

        mixup_fn = Mixup(
            mixup_alpha=cfg.mixup["mixup_alpha"],
            cutmix_alpha=cfg.mixup["cutmix_alpha"],
            prob=cfg.mixup["prob"],
            switch_prob=cfg.mixup["switch_prob"],
            mode="batch",
            label_smoothing=cfg.loss.get("label_smoothing", 0.0),
            num_classes=head_classes,
        )

    # ----- EMA -----
    ema = None
    if cfg.train.get("ema"):
        EMA = build_ema(model)
        ema = EMA(model, decay=cfg.train.get("ema_decay", 0.9998))

    scaler = torch.amp.GradScaler(enabled=cfg.train["amp"] and device.type == "cuda")
    logger = CSVLogger(out_dir / "train_log.csv")
    save_json(cfg.to_dict(), out_dir / "config_snapshot.json")
    save_json({"env": env_info(), "classes": class_names}, out_dir / "run_meta.json")

    best_f1, best_epoch, no_improve = -1.0, -1, 0
    select_metric = cfg.train.get("select_metric", "macro_f1")
    assert select_metric in ("macro_f1", "accuracy"), f"select_metric lạ: {select_metric}"
    global_epoch = 0
    t0 = time.time()

    for pi, phase in enumerate(cfg.phases):
        set_unfreeze(model, phase["unfreeze"])
        _, trainable = count_params(model)
        print(f"\n=== Pha {pi+1}/{len(cfg.phases)} | unfreeze={phase['unfreeze']} "
              f"| trainable={trainable/1e6:.1f}M | lr={phase['lr']} | epochs={phase['epochs']} ===")

        optimizer = torch.optim.AdamW(
            build_param_groups(model, cfg.optim["weight_decay"]),
            lr=phase["lr"], betas=tuple(cfg.optim.get("betas", (0.9, 0.999))),
        )
        total_steps = steps_per_epoch * phase["epochs"]
        scheduler = build_scheduler(optimizer, phase.get("warmup", 1) * steps_per_epoch, total_steps)

        for _ in range(phase["epochs"]):
            global_epoch += 1
            if drw_start and global_epoch == drw_start:
                set_class_weight(criterion, cw)
                print(f"[loss] DRW: bật trọng số lớp từ epoch {global_epoch}")
            tr = train_one_epoch(model, train_loader, criterion, optimizer, scaler,
                                 scheduler, device, cfg, mixup_fn, ema, channels_last)
            eval_model = ema.module if ema is not None else model
            if swa_start and global_epoch >= swa_start:
                cur = (eval_model.backbone if exp_on else eval_model).state_dict()
                if swa_state is None:
                    swa_state = {k: v.detach().float().clone() for k, v in cur.items()}
                else:
                    for k, v in cur.items():
                        if v.is_floating_point():
                            swa_state[k].mul_(swa_n / (swa_n + 1)).add_(v.detach().float(), alpha=1 / (swa_n + 1))
                swa_n += 1
            val_metrics, _, _ = evaluate(eval_model, val_loader, device,
                                         tta_enabled=False, channels_last=channels_last)

            row = {"epoch": global_epoch, "phase": pi + 1, **tr,
                   "val_acc": val_metrics["accuracy"],
                   "val_macro_f1": val_metrics["macro_f1"],
                   "val_weighted_f1": val_metrics["weighted_f1"],
                   "elapsed_min": round((time.time() - t0) / 60, 1)}
            logger.log(row)
            print(f"[ep {global_epoch:02d}] loss={tr['train_loss']:.3f} "
                  f"val_acc={val_metrics['accuracy']:.4f} "
                  f"val_macroF1={val_metrics['macro_f1']:.4f} lr={tr['lr']:.2e}")

            # chọn checkpoint theo train.select_metric (mặc định macro_f1; 'accuracy' cho biến thể tối ưu accuracy)
            if val_metrics[select_metric] > best_f1:
                best_f1, best_epoch, no_improve = val_metrics[select_metric], global_epoch, 0
                weights = eval_model.backbone.state_dict() if exp_on else eval_model.state_dict()
                extra = {"fine_classes": fine_classes, "fine_to_coarse": fine_to_coarse} if fine_classes else {}
                if cfg.data.get("color_constancy"):
                    extra["color_constancy"] = cfg.data["color_constancy"]
                save_checkpoint(
                    out_dir / "best.pt",
                    model=weights, classes=class_names, **extra,
                    epoch=global_epoch, val_macro_f1=val_metrics["macro_f1"],
                    val_accuracy=val_metrics["accuracy"], select_metric=select_metric,
                    model_name=cfg.model["name"], img_size=cfg.data["img_size"],
                )
            else:
                no_improve += 1
                if no_improve >= cfg.train.get("early_stop_patience", 999):
                    print(f"[early-stop] {no_improve} epoch không cải thiện.")
                    break
        else:
            continue
        break  # thoát cả 2 vòng khi early-stop

    print(f"\n[best] epoch={best_epoch} val_{select_metric}={best_f1:.4f}")

    # ----- Test với best checkpoint + TTA -----
    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    (model.backbone if exp_on else model).load_state_dict(ckpt["model"])
    test_metrics, y_true, y_pred = evaluate(
        model, test_loader, device, tta_enabled=cfg.tta.get("enabled", True),
        channels_last=channels_last,
    )
    print("\n===== TEST (best + TTA) =====")
    print({k: round(v, 4) for k, v in test_metrics.items()})
    print(report_text(y_true, y_pred, class_names))

    from skinclf.metrics import full_report
    save_json(full_report(y_true, y_pred, class_names), out_dir / "test_report.json")

    # ----- SWA: lưu thành một run riêng <out>_swa (không chọn checkpoint, lấy trung bình cuối) -----
    if swa_state is not None:
        ref = (model.backbone if exp_on else model).state_dict()
        swa_weights = {k: swa_state[k].to(ref[k].dtype) for k in ref}
        (model.backbone if exp_on else model).load_state_dict(swa_weights)
        val_swa, _, _ = evaluate(model, val_loader, device, tta_enabled=False, channels_last=channels_last)
        swa_dir = Path(str(out_dir) + "_swa")
        swa_dir.mkdir(parents=True, exist_ok=True)
        extra = {"fine_classes": fine_classes, "fine_to_coarse": fine_to_coarse} if fine_classes else {}
        save_checkpoint(swa_dir / "best.pt", model={k: v.cpu() for k, v in swa_weights.items()},
                        classes=class_names, **extra, epoch=global_epoch, swa_epochs=swa_n,
                        val_macro_f1=val_swa["macro_f1"], val_accuracy=val_swa["accuracy"],
                        model_name=cfg.model["name"], img_size=cfg.data["img_size"])
        t_swa, yt, yp = evaluate(model, test_loader, device, tta_enabled=cfg.tta.get("enabled", True),
                                 channels_last=channels_last)
        save_json(full_report(yt, yp, class_names), swa_dir / "test_report.json")
        print(f"[swa] {swa_n} epoch · val macro-F1 {val_swa['macro_f1']:.4f} · test acc {t_swa['accuracy']:.4f} → {swa_dir}")
    print(f"[done] tổng thời gian {round((time.time()-t0)/60,1)} phút → {out_dir}")


if __name__ == "__main__":
    main()
