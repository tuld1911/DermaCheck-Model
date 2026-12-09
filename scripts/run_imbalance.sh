#!/usr/bin/env bash
# Đợt thí nghiệm 2026-11: (I) xử lý mất cân bằng · (P) kỹ thuật từ bài báo · (C) kết hợp.
# Mọi lựa chọn chỉ dựa trên val Fitz-C (hoặc CV trên train); DDI / PAD chỉ để test.
# Chạy nền:  nohup setsid bash scripts/run_imbalance.sh </dev/null >/dev/null 2>&1 &   · theo dõi: cat imb.status
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}   # đặt PY=<đường dẫn python của venv> nếu cần
export PYTHONUNBUFFERED=1
mkdir -p logs
S=imb.status; : > "$S"
log() { echo "$(date +%T) $*" >> "$S"; }

train() {  # train <config-name>
  local n=$1
  if [ -f "runs/$n/test_report.json" ]; then log "SKIP $n"; return; fi
  log "START $n"
  if $PY scripts/train.py --config "configs/$n.yaml" > "logs/$n.log" 2>&1; then log "DONE  $n"; else log "FAIL  $n"; fi
}
evalr() {  # evalr <out-dir> <run...>
  local out=$1; shift
  local R=(); for r in "$@"; do [ -f "runs/$r/best.pt" ] && R+=("runs/$r"); done
  [ ${#R[@]} -eq 0 ] && return
  $PY scripts/evaluate_external.py --runs "${R[@]}" --indomain data/splits_fitz3/test.csv \
      --external data/external/ddi.csv data/external/pad.csv --out "$out" >> logs/imb_eval.log 2>&1 \
    && log "EVAL ok → $out: $*" || log "EVAL FAIL → $out: $*"
}
predval() { local R=(); for r in "$@"; do [ -f "runs/$r/best.pt" ] && R+=("runs/$r"); done
  $PY scripts/predict_split.py --runs "${R[@]}" --out reports/results_imb >> logs/imb_val.log 2>&1 \
    && log "VAL preds ok ($#)" || log "VAL preds FAIL"; }

IMB="none focal cwinv cweff ros11 ros12 rus11 la drw"

# ---- I: mất cân bằng, seed 42 ----
for m in $IMB; do train "fitz3i_${m}_s42"; done
# ---- P: SWA + Swin-T nhãn chi tiết ----
train fitz3p_swa
train fitz3x_fine_swin
# ---- I: seed 43 (độ ổn định, tương tự 'các fold' trong tài liệu) ----
for m in $IMB; do train "fitz3i_${m}_s43"; done

# ---- đánh giá ----
IR=(); for m in $IMB; do IR+=("fitz3i_${m}_s42" "fitz3i_${m}_s43"); done
evalr reports/results_imb "${IR[@]}"
evalr reports/results_exp fitz3p_swa fitz3p_swa_swa fitz3x_fine_swin

# ---- I (hậu xử lý): cRT + SMOTE / ADASYN / ROS / RUS / class weight trên không gian đặc trưng ----
for pair in "fitz3i_none_s42:none_s42" "fitz3_convnext_tiny:base"; do
  r=${pair%%:*}; t=${pair##*:}
  if [ -f "runs/$r/best.pt" ]; then
    $PY scripts/imbalance_posthoc.py --run "runs/$r" --tag "$t" > "logs/crt_$t.log" 2>&1 && log "CRT ok $t" || log "CRT FAIL $t"
  fi
done

# ---- P: WiSE-FT (không train) ----
for r in fitz3_convnext_tiny soupfine6_uniform; do
  $PY scripts/wise_ft.py --run "runs/$r" > "logs/wise_$r.log" 2>&1 && log "WISE ok $r" || log "WISE FAIL $r"
done
evalr reports/results_exp fitz3_convnext_tiny_wise050 fitz3_convnext_tiny_wiseval soupfine6_uniform_wise050 soupfine6_uniform_wiseval

# ---- C: xác suất trên VAL cho các model sẽ chọn ngưỡng / trọng số quyết định ----
predval "${IR[@]}" fitz3_convnext_tiny fitz3x_seed43 fitz3n_convnext_tiny soupfine6_uniform soup3_uniform \
  fitz3x_fine fitz3x_fine_color fitz3x_fine_b0 fitz3x_fine_r50 fitz3x_fine_v2s fitz3x_fine_swin \
  fitz3_effnet_b0 fitz3_resnet50 fitz3_effnetv2s fitz3p_swa fitz3p_swa_swa \
  fitz3_convnext_tiny_wise050 soupfine6_uniform_wise050

# ---- C: ensemble cố định trước: thêm Swin-T vào ensemble tốt nhất ----
if [ -f reports/results_exp/preds/fitz3x_fine_swin__ddi.csv ]; then
  $PY scripts/ensemble_preds.py --name fine_arch_swin --runs soupfine6_uniform fitz3x_fine_b0 fitz3x_fine_r50 \
      fitz3x_fine_v2s fitz3x_fine_swin >> logs/imb_ens.log 2>&1 && log "ENS ok fine_arch_swin" || log "ENS FAIL"
fi

# ---- P: độ phân giải 384 (lâu nhất, để cuối) ----
train fitz3p_res384
evalr reports/results_exp fitz3p_res384
predval fitz3p_res384
log "ALL_DONE"
