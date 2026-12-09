#!/usr/bin/env bash
# WiSE-FT cho từng thành viên ensemble soup + 3 backbone + Swin-T. α mỗi model chọn CHỈ trên val Fitz-C;
# ensemble = trung bình xác suất các thành viên ở α theo val (soup: α theo val = 1,0 → giữ nguyên).
# Thêm bản đặt trước α = 0,5 cho mọi thành viên (giá trị mặc định của bài báo). DDI / PAD chỉ test.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}   # đặt PY=<đường dẫn python của venv> nếu cần
export PYTHONUNBUFFERED=1
S=wise.status; : > "$S"; log() { echo "$(date +%T) $*" >> "$S"; }
M="fitz3x_fine_b0 fitz3x_fine_r50 fitz3x_fine_v2s fitz3x_fine_swin"
for r in $M; do
  [ -f "runs/${r}_wise.json" ] || { $PY scripts/wise_ft.py --run "runs/$r" > "logs/wise_$r.log" 2>&1 && log "WISE ok $r" || log "WISE FAIL $r"; }
done
pick() {  # run có α theo val
  $PY - "$1" <<'PYE'
import json, sys
r = sys.argv[1]; a = json.load(open(f"runs/{r}_wise.json"))["alpha_val_best"]
print(r if a == 1.0 else f"{r}_wise050" if a == 0.5 else f"{r}_wiseval")
PYE
}
W=(); V=(); for r in $M; do W+=("runs/${r}_wise050"); [ -d "runs/${r}_wiseval" ] && W+=("runs/${r}_wiseval"); done
$PY scripts/evaluate_external.py --runs "${W[@]}" --indomain data/splits_fitz3/test.csv \
    --external data/external/ddi.csv data/external/pad.csv --out reports/results_exp >> logs/wise_eval.log 2>&1 \
  && log "EVAL ok" || log "EVAL FAIL"
$PY scripts/predict_split.py --runs "${W[@]}" runs/soupfine6_uniform_wise050 --out reports/results_imb >> logs/wise_eval.log 2>&1 \
  && log "VAL preds ok" || log "VAL preds FAIL"
SEL=(soupfine6_uniform); for r in $M; do SEL+=("$(pick "$r")"); done
log "chọn theo val: ${SEL[*]}"
$PY scripts/ensemble_preds.py --name fine_arch_swin_wiseval --runs "${SEL[@]}" >> logs/wise_eval.log 2>&1 && log "ENS ok wiseval" || log "ENS FAIL wiseval"
F5=(soupfine6_uniform_wise050); for r in $M; do F5+=("${r}_wise050"); done
$PY scripts/ensemble_preds.py --name fine_arch_swin_wise050 --runs "${F5[@]}" >> logs/wise_eval.log 2>&1 && log "ENS ok wise050" || log "ENS FAIL wise050"
log "ALL_DONE"
