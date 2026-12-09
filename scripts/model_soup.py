"""Model soup (Wortsman et al., ICML 2022): trung bình trọng số của nhiều model fine-tune từ cùng một pretrained.

Không train thêm. Chỉ dùng tập validation Fitzpatrick17k-C để xếp hạng và chọn — DDI / PAD chỉ để test.
  uniform : trung bình đều mọi model trong danh sách.
  greedy  : xếp model theo val macro-F1 (giảm dần), thêm lần lượt; chỉ giữ nếu val macro-F1 của soup không giảm.

    python scripts/model_soup.py --name soup3 --runs runs/fitz3_convnext_tiny runs/fitz3x_seed43 ... \
        --splits data/splits_fitz3
Kết quả: runs/<name>_uniform/best.pt, runs/<name>_greedy/best.pt (+ soup.json) → scripts/evaluate_external.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import timm
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skinclf.data import SkinDataset, build_transforms  # noqa: E402
from skinclf.engine import evaluate  # noqa: E402
from skinclf.experiments import ExpModel  # noqa: E402
from skinclf.utils import get_device  # noqa: E402


def build(ckpt: dict, device):
    fine = ckpt.get("fine_to_coarse")
    m = timm.create_model(ckpt["model_name"], pretrained=False,
                          num_classes=len(fine) if fine else len(ckpt["classes"]))
    m.load_state_dict(ckpt["model"])
    if fine:
        m = ExpModel(m, fine, len(ckpt["classes"]))
    return m.to(device).to(memory_format=torch.channels_last).eval()


def average(states: list[dict]) -> dict:
    out = {}
    for k, v in states[0].items():
        if v.is_floating_point():
            out[k] = sum(s[k].float() for s in states) / len(states)
        else:
            out[k] = v.clone()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--splits", type=Path, default=Path("data/splits_fitz3"))
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    device = get_device()

    ckpts = {r: torch.load(r / "best.pt", map_location="cpu", weights_only=False) for r in a.runs}
    ref = next(iter(ckpts.values()))
    keys = ("model_name", "img_size", "classes", "fine_to_coarse", "color_constancy")
    for r, c in ckpts.items():
        assert all(c.get(k) == ref.get(k) for k in keys), f"{r} khác kiến trúc / lớp / tiền xử lý với {a.runs[0]}"
    val = SkinDataset(a.splits / "val.csv",
                      build_transforms(ref["img_size"], train=False, color_constancy=ref.get("color_constancy")))
    dl = DataLoader(val, batch_size=a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=True)

    def val_f1(state: dict) -> float:
        m = build({**ref, "model": state}, device)
        metrics, _, _ = evaluate(m, dl, device, tta_enabled=False, channels_last=True)
        del m
        return metrics["macro_f1"]

    scores = {r: val_f1(c["model"]) for r, c in ckpts.items()}
    order = sorted(scores, key=scores.get, reverse=True)
    for r in order:
        print(f"  {r.name:24s} val macro-F1 {scores[r]:.4f}")

    uniform = average([ckpts[r]["model"] for r in order])
    f_uni = val_f1(uniform)
    print(f"[uniform] {len(order)} model → val macro-F1 {f_uni:.4f}")

    chosen, best = [order[0]], scores[order[0]]
    for r in order[1:]:
        cand = average([ckpts[x]["model"] for x in chosen + [r]])
        f = val_f1(cand)
        keep = f >= best
        print(f"[greedy] + {r.name:24s} → {f:.4f} {'giữ' if keep else 'bỏ'}")
        if keep:
            chosen, best = chosen + [r], f
    greedy = average([ckpts[r]["model"] for r in chosen])

    meta = {k: ref[k] for k in ("classes", "model_name", "img_size") if k in ref}
    for k in ("fine_classes", "fine_to_coarse", "color_constancy"):
        if ref.get(k) is not None:
            meta[k] = ref[k]
    for kind, state, members, f in (("uniform", uniform, order, f_uni), ("greedy", greedy, chosen, best)):
        out = Path("runs") / f"{a.name}_{kind}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({**meta, "model": state, "soup": kind, "members": [r.name for r in members],
                    "val_macro_f1": f}, out / "best.pt")
        (out / "soup.json").write_text(json.dumps({"kind": kind, "members": [r.name for r in members],
                                                   "val_macro_f1": f,
                                                   "member_val_macro_f1": {r.name: scores[r] for r in order}},
                                                  indent=2, ensure_ascii=False))
        print(f"→ {out} ({len(members)} model, val macro-F1 {f:.4f})")


if __name__ == "__main__":
    main()
