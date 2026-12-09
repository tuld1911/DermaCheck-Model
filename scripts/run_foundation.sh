#!/usr/bin/env bash
# Foundation model: trích đặc trưng (đóng băng) → linear probe trên Fitz-C (3 nhóm và 114 bệnh) → so sánh.
# DDI / PAD chỉ để test. Chạy:  MODELS="dinov2_b monet panderm_l" setsid nohup bash scripts/run_foundation.sh </dev/null >/dev/null 2>&1 &
# PanDerm cần PANDERM_REPO, PANDERM_CKPT (xem scripts/foundation_features.py).
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}   # đặt PY=<đường dẫn python của venv> nếu cần
export PYTHONUNBUFFERED=1
mkdir -p logs
S=fm.status; : > "$S"
log() { echo "$(date +%T) $*" >> "$S"; }
for m in ${MODELS:-dinov2_b monet}; do
  if [ ! -f "features/$m/pad.npz" ]; then
    log "START features $m"
    $PY scripts/foundation_features.py --model "$m" > "logs/fm_${m}_features.log" 2>&1 || { log "FAIL  features $m"; continue; }
  fi
  log "START probe $m"
  $PY scripts/linear_probe.py --model "$m" > "logs/fm_${m}_probe.log" 2>&1 && \
  $PY scripts/linear_probe.py --model "$m" --fine > "logs/fm_${m}_probe_fine.log" 2>&1 && log "DONE  $m" || log "FAIL  probe $m"
done
$PY scripts/compare_experiments.py > logs/fm_compare.log 2>&1 && log "ALL_DONE" || log "COMPARE_FAIL"
