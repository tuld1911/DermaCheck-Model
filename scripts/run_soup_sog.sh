#!/usr/bin/env bash
# Model soup (không train) + Shades of Gray (1 run) → đánh giá DDI / PAD (chỉ test) → bảng so sánh.
# Chạy nền:  setsid nohup bash scripts/run_soup_sog.sh </dev/null >/dev/null 2>&1 &   · theo dõi: cat soup.status
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}   # đặt PY=<đường dẫn python của venv> nếu cần
export PYTHONUNBUFFERED=1
mkdir -p logs
S=soup.status; : > "$S"
log() { echo "$(date +%T) $*" >> "$S"; }

# 1) soup 6 model ConvNeXt 3 lớp (cùng pretrained, khác seed / dữ liệu xáo / kỹ thuật) — chọn chỉ theo val Fitz-C
log "START soup3"
$PY scripts/model_soup.py --name soup3 --runs runs/fitz3_convnext_tiny runs/fitz3n_convnext_tiny runs/fitz3x_color \
    runs/fitz3x_nomix runs/fitz3x_fairdisco runs/fitz3x_seed43 > logs/soup3.log 2>&1 && log "DONE  soup3" || log "FAIL  soup3"
# 2) soup 2 model nhãn chi tiết (114 bệnh)
log "START soupfine"
$PY scripts/model_soup.py --name soupfine --runs runs/fitz3x_fine runs/fitz3x_fine_color \
    > logs/soupfine.log 2>&1 && log "DONE  soupfine" || log "FAIL  soupfine"
# 3) Shades of Gray
if [ ! -f runs/fitz3x_sog/test_report.json ]; then
  log "START sog"
  $PY scripts/train.py --config configs/fitz3x_sog.yaml > logs/fitz3x_sog.log 2>&1 && log "DONE  sog" || log "FAIL  sog"
fi
# 4) đánh giá + so sánh
RUNS=(); for r in soup3_uniform soup3_greedy soupfine_uniform soupfine_greedy fitz3x_sog; do
  [ -f "runs/$r/best.pt" ] && RUNS+=("runs/$r"); done
log "EVAL ${RUNS[*]}"
$PY scripts/evaluate_external.py --runs "${RUNS[@]}" --indomain data/splits_fitz3/test.csv \
    --external data/external/ddi.csv data/external/pad.csv --out reports/results_exp > logs/soup_eval.log 2>&1 \
  && $PY scripts/compare_experiments.py > logs/soup_compare.log 2>&1 && log "ALL_DONE" || log "EVAL_FAIL"
