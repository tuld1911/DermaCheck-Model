#!/usr/bin/env bash
# Hàng đợi lượt 2: chờ run_fitz3.sh xong (ALL_DONE/EVAL_FAIL) rồi train 4 biến thể "lấy mẫu tự nhiên"
# (configs/fitz3n_*.yaml), sau đó đánh giá chung cả 8 run.
# Chạy nền:  nohup setsid bash scripts/run_fitz3n.sh </dev/null >/dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}   # đặt PY=<đường dẫn python của venv> nếu cần
export PYTHONUNBUFFERED=1
mkdir -p logs
STATUS=fitz3n.status
echo "$(date +%T) WAIT lượt 1 (fitz3.status)" > "$STATUS"
until grep -qE "ALL_DONE|EVAL_FAIL" fitz3.status 2>/dev/null; do sleep 60; done

MODELS=(effnet_b0 resnet50 convnext_tiny effnetv2s)
for m in "${MODELS[@]}"; do
  if [ -f "runs/fitz3n_${m}/test_report.json" ]; then echo "$(date +%T) SKIP ${m}" >> "$STATUS"; continue; fi
  echo "$(date +%T) START ${m}" >> "$STATUS"
  if $PY scripts/train.py --config "configs/fitz3n_${m}.yaml" > "logs/fitz3n_${m}.log" 2>&1; then
    echo "$(date +%T) DONE  ${m}" >> "$STATUS"
  else
    echo "$(date +%T) FAIL  ${m}" >> "$STATUS"
  fi
done

RUNS=()
for v in fitz3 fitz3n; do for m in "${MODELS[@]}"; do
  [ -f "runs/${v}_${m}/best.pt" ] && RUNS+=("runs/${v}_${m}"); done; done
echo "$(date +%T) EVAL ${#RUNS[@]} runs" >> "$STATUS"
$PY scripts/evaluate_external.py --runs "${RUNS[@]}" --indomain data/splits_fitz3/test.csv \
    --external data/external/ddi.csv data/external/pad.csv --out reports/results_fitz3 \
    > logs/fitz3_eval_all.log 2>&1 \
  && echo "$(date +%T) ALL_DONE" >> "$STATUS" || echo "$(date +%T) EVAL_FAIL" >> "$STATUS"
