#!/usr/bin/env bash
# Thí nghiệm cải thiện tổng quát hoá (DDI / PAD chỉ để test) — ConvNeXt-Tiny, cùng recipe với fitz3_convnext_tiny.
# Chạy nền:  nohup setsid bash scripts/run_experiments.sh </dev/null >/dev/null 2>&1 &
# Theo dõi:  cat exp.status ; tail -f logs/fitz3x_<tên>.log
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}   # đặt PY=<đường dẫn python của venv> nếu cần
export PYTHONUNBUFFERED=1
mkdir -p logs
STATUS=exp.status
: > "$STATUS"
EXPS=(${EXPS:-fine color nomix fairdisco seed43})   # thứ tự ưu tiên; đổi bằng EXPS="fine color" bash ...

for e in "${EXPS[@]}"; do
  if [ -f "runs/fitz3x_${e}/test_report.json" ]; then
    echo "$(date +%T) SKIP ${e} (đã có kết quả)" >> "$STATUS"; continue
  fi
  echo "$(date +%T) START ${e}" >> "$STATUS"
  if $PY scripts/train.py --config "configs/fitz3x_${e}.yaml" > "logs/fitz3x_${e}.log" 2>&1; then
    echo "$(date +%T) DONE  ${e}" >> "$STATUS"
  else
    echo "$(date +%T) FAIL  ${e} (xem logs/fitz3x_${e}.log)" >> "$STATUS"
  fi
done

RUNS=(); for e in "${EXPS[@]}"; do [ -f "runs/fitz3x_${e}/best.pt" ] && RUNS+=("runs/fitz3x_${e}"); done
echo "$(date +%T) EVAL ${RUNS[*]}" >> "$STATUS"
$PY scripts/evaluate_external.py --runs "${RUNS[@]}" \
    --indomain data/splits_fitz3/test.csv --external data/external/ddi.csv data/external/pad.csv \
    --out reports/results_exp > logs/fitz3x_eval.log 2>&1 \
  && $PY scripts/compare_experiments.py > logs/fitz3x_compare.log 2>&1 \
  && echo "$(date +%T) ALL_DONE" >> "$STATUS" || echo "$(date +%T) EVAL_FAIL" >> "$STATUS"
