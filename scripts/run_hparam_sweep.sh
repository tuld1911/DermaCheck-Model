#!/usr/bin/env bash
# Dò hyperparameter ConvNeXt-Tiny (recipe luận văn): 5 biến thể × 2 seed → chọn theo val (scripts/select_hparams.py)
# → nếu có thay đổi: train cấu hình gộp (2 seed) rồi đánh giá MỘT lần trên test Fitz-C, DDI, PAD.
# Chạy nền: setsid nohup bash scripts/run_hparam_sweep.sh </dev/null >/dev/null 2>&1 &   · theo dõi: cat hparam.status
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}   # đặt PY=<đường dẫn python của venv> nếu cần
export PYTHONUNBUFFERED=1
mkdir -p logs
S=hparam.status; : > "$S"
log() { echo "$(date +%T) $*" >> "$S"; }
for v in lr3_5e-5 lr3_2e-4 gamma0 gamma1 wd0.01; do
  for seed in 42 43; do
    r=fitz3h_${v}_s${seed}
    [ -f "runs/$r/train_log.csv" ] && [ -f "runs/$r/best.pt" ] && { log "SKIP $r"; continue; }
    log "START $r"
    $PY scripts/train.py --config "configs/$r.yaml" > "logs/$r.log" 2>&1 && log "DONE  $r" || log "FAIL  $r"
  done
done
$PY scripts/select_hparams.py > logs/hparam_select.log 2>&1 && log "SELECT done" || { log "SELECT_FAIL"; exit 1; }
if [ -f configs/fitz3h_selected_s42.yaml ]; then
  for seed in 42 43; do
    r=fitz3h_selected_s${seed}
    log "START $r"
    $PY scripts/train.py --config "configs/$r.yaml" > "logs/$r.log" 2>&1 && log "DONE  $r" || log "FAIL  $r"
  done
  $PY scripts/evaluate_external.py --runs runs/fitz3h_selected_s42 runs/fitz3h_selected_s43 \
      --indomain data/splits_fitz3/test.csv --external data/external/ddi.csv data/external/pad.csv \
      --out reports/results_hparam > logs/hparam_eval.log 2>&1 && log "EVAL done" || log "EVAL_FAIL"
else
  log "NO_CHANGE (giữ cấu hình luận văn)"
fi
log "ALL_DONE"
