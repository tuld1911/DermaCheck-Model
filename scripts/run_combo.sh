#!/usr/bin/env bash
# Kết hợp kỹ thuật (DDI / PAD chỉ test; thành phần cố định trước, soup chọn theo val Fitz-C):
#  A) thêm 4 run ConvNeXt nhãn chi tiết (đổi seed)   B) soup 6 model nhãn chi tiết
#  C) nhãn chi tiết cho EfficientNet-B0 / ResNet-50 / EfficientNetV2-S
#  D) ensemble: soup nhãn chi tiết + 3 backbone nhãn chi tiết · soup 3 lớp + soup nhãn chi tiết · tất cả
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}   # đặt PY=<đường dẫn python của venv> nếu cần
export PYTHONUNBUFFERED=1
S=combo.status; : > "$S"
log() { echo "$(date +%T) $*" >> "$S"; }

log "A+C train"
EXPS="fine_s44 fine_color_s44 fine_s45 fine_color_s45 fine_b0 fine_r50 fine_v2s" bash scripts/run_experiments.sh
cp exp.status exp_combo.status; log "A+C done: $(grep -c DONE exp_combo.status) DONE, $(grep -c FAIL exp_combo.status) FAIL"

log "B soupfine6"
$PY scripts/model_soup.py --name soupfine6 --runs runs/fitz3x_fine runs/fitz3x_fine_color runs/fitz3x_fine_s44 \
    runs/fitz3x_fine_color_s44 runs/fitz3x_fine_s45 runs/fitz3x_fine_color_s45 > logs/soupfine6.log 2>&1 \
  && $PY scripts/evaluate_external.py --runs runs/soupfine6_uniform runs/soupfine6_greedy --indomain data/splits_fitz3/test.csv \
       --external data/external/ddi.csv data/external/pad.csv --out reports/results_exp > logs/soupfine6_eval.log 2>&1 \
  && log "B done" || log "B FAIL"

log "D ensembles"
E() { $PY scripts/ensemble_preds.py --name "$1" --runs "${@:2}" >> logs/combo_ens.log 2>&1 || log "ens $1 FAIL"; }
E fine_arch      soupfine6_uniform fitz3x_fine_b0 fitz3x_fine_r50 fitz3x_fine_v2s
E soups          soup3_uniform soupfine6_uniform
E soups_arch     soup3_uniform soupfine6_uniform fitz3x_fine_b0 fitz3x_fine_r50 fitz3x_fine_v2s \
                 fitz3_effnet_b0 fitz3_resnet50 fitz3_effnetv2s
log "D done"
$PY scripts/compare_experiments.py > logs/combo_compare.log 2>&1 && log "ALL_DONE" || log "COMPARE_FAIL"
