#!/usr/bin/env bash
# Train tuần tự 4 model trên Fitzpatrick17k-C (3 lớp), rồi đánh giá in-domain + external.
# Chạy nền:  nohup setsid bash scripts/run_fitz3.sh </dev/null >/dev/null 2>&1 &
# Theo dõi:  cat fitz3.status ; tail -f logs/fitz3_<model>.log
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}   # đặt PY=<đường dẫn python của venv> nếu cần
export PYTHONUNBUFFERED=1
mkdir -p logs
STATUS=fitz3.status
: > "$STATUS"

for m in effnet_b0 resnet50 convnext_tiny effnetv2s; do
  if [ -f "runs/fitz3_${m}/test_report.json" ]; then
    echo "$(date +%T) SKIP ${m} (đã có kết quả)" >> "$STATUS"; continue
  fi
  echo "$(date +%T) START ${m}" >> "$STATUS"
  if $PY scripts/train.py --config "configs/fitz3_${m}.yaml" > "logs/fitz3_${m}.log" 2>&1; then
    echo "$(date +%T) DONE  ${m}" >> "$STATUS"
  else
    echo "$(date +%T) FAIL  ${m} (xem logs/fitz3_${m}.log)" >> "$STATUS"
  fi
done

EXT=()
for f in data/external/ddi.csv data/external/pad.csv; do [ -f "$f" ] && EXT+=("$f"); done
RUNS=(); for m in effnet_b0 resnet50 convnext_tiny effnetv2s; do
  [ -f "runs/fitz3_${m}/best.pt" ] && RUNS+=("runs/fitz3_${m}"); done
echo "$(date +%T) EVAL ${RUNS[*]} | external: ${EXT[*]:-none}" >> "$STATUS"
$PY scripts/evaluate_external.py --runs "${RUNS[@]}" \
    --indomain data/splits_fitz3/test.csv --external "${EXT[@]}" \
    --out reports/results_fitz3 > logs/fitz3_eval.log 2>&1 \
  && echo "$(date +%T) ALL_DONE" >> "$STATUS" || echo "$(date +%T) EVAL_FAIL" >> "$STATUS"
