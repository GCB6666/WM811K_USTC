#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA="${DATA:-/home/gcb/python_project/final_project/dataset/LSWMD.pkl}"
BASE_ROOT="${BASE_ROOT:-/home/gcb/python_project/wafer_course_max_macro_v1/outputs/course_strict_holdout_v3}"
OUT_DIR="${1:-outputs/course_cnn_aux_v1}"

cd "$ROOT"

bash scripts/prepare_cnn_aux_workspace.sh "${OUT_DIR}"

echo "[$(date -Is)] train/reuse CNN auxiliary branch"
PYTHON_BIN="${PYTHON_BIN}" DATA="${DATA}" BASE_ROOT="${BASE_ROOT}" bash scripts/run_cnn_aux_branch.sh "${OUT_DIR}"

echo "[$(date -Is)] create CNN TTA8 prediction source"
"${PYTHON_BIN}" scripts/predict_checkpoint_tta_source.py \
  --out-dir "${OUT_DIR}" \
  --run-name round2_wafer_cnn_128_aux_seed42 \
  --source-name round2_wafer_cnn_128_aux_seed42_tta8 \
  --folds all \
  --splits oof,holdout \
  --tta 8

echo "[$(date -Is)] build high-confidence geometry pseudo labels"
"${PYTHON_BIN}" scripts/geometry_pseudo_label_candidates.py \
  --out-dir "${OUT_DIR}" \
  --geometry-root "${BASE_ROOT}" \
  --data "${DATA}"

echo "[$(date -Is)] train pseudo-label geometry sources"
"${PYTHON_BIN}" scripts/geometry_selftrain_experiment.py \
  --out-dir "${OUT_DIR}" \
  --geometry-root "${BASE_ROOT}" \
  --pseudo-weight 0.25

link_pseudo_source() {
  local source="$1"
  mkdir -p "${OUT_DIR}/oof/${source}/fold_0" "${OUT_DIR}/holdout/${source}"
  ln -sfn "${ROOT}/${OUT_DIR}/analysis/geometry_selftrain/${source}/oof/predictions.csv" \
    "${OUT_DIR}/oof/${source}/fold_0/predictions.csv"
  ln -sfn "${ROOT}/${OUT_DIR}/analysis/geometry_selftrain/${source}/holdout/predictions.csv" \
    "${OUT_DIR}/holdout/${source}/predictions.csv"
}

link_pseudo_source geometry_extratrees_f77_fast_pseudo_w0.25
link_pseudo_source geometry_lgbm_f77_fast_pseudo_w0.25

SOURCES="geometry_extratrees_f77_fast,geometry_extratrees_f77_fast_pseudo_w0.25,geometry_lgbm_f77_fast,geometry_lgbm_f77_fast_pseudo_w0.25,round1_swin_l_224_maxacc_fast_seed42,round2_wafer_cnn_128_aux_seed42,round2_wafer_cnn_128_aux_seed42_tta8"

echo "[$(date -Is)] OOF-select enhanced fusion and apply once to sealed holdout"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py \
  --out-dir "${OUT_DIR}" \
  blend \
  --sources "${SOURCES}" \
  --accuracy-floor 0.98 \
  --apply-holdout

"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py \
  --out-dir "${OUT_DIR}" \
  report \
  --predictions "${OUT_DIR}/blend/best/oof_predictions.csv"

echo "[$(date -Is)] enhanced CNN auxiliary fusion done -> ${ROOT}/${OUT_DIR}"
