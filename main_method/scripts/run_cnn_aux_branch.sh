#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA="${DATA:-${ROOT}/../dataset/LSWMD.pkl}"
OUT_DIR="${1:-outputs/course_cnn_aux_v1}"
EPOCHS="${EPOCHS:-6}"
FOLDS="${FOLDS:-all}"
CNN_SOURCE="${CNN_SOURCE:-round2_wafer_cnn_128_aux_seed42}"
CNN_FLOOR="${CNN_FLOOR:-0.005}"
CNN_CAP="${CNN_CAP:-0.03}"
BASE_SOURCES="geometry_extratrees_f77_fast,geometry_lgbm_f77_fast,round1_swin_l_224_maxacc_fast_seed42"
ALL_SOURCES="${BASE_SOURCES},${CNN_SOURCE}"

cd "$ROOT"

bash scripts/prepare_cnn_aux_workspace.sh "${OUT_DIR}"

echo "[$(date -Is)] train lightweight CNN auxiliary branch -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py \
  --out-dir "${OUT_DIR}" \
  train \
  --model-keys cnn_aux \
  --seeds 42 \
  --folds "${FOLDS}" \
  --round 2 \
  --epochs "${EPOCHS}"

echo "[$(date -Is)] predict CNN OOF -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py \
  --out-dir "${OUT_DIR}" \
  predict-oof \
  --model-keys cnn_aux \
  --seeds 42 \
  --folds "${FOLDS}" \
  --round 2 \
  --tta 1

echo "[$(date -Is)] predict CNN sealed holdout -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py \
  --out-dir "${OUT_DIR}" \
  predict-holdout \
  --model-keys cnn_aux \
  --seeds 42 \
  --folds "${FOLDS}" \
  --round 2 \
  --tta 1

echo "[$(date -Is)] blend original sources + capped CNN auxiliary source -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py \
  --out-dir "${OUT_DIR}" \
  blend \
  --sources "${ALL_SOURCES}" \
  --accuracy-floor 0.98 \
  --source-weight-floors "${CNN_SOURCE}=${CNN_FLOOR}" \
  --source-weight-caps "${CNN_SOURCE}=${CNN_CAP}" \
  --apply-holdout

"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py \
  --out-dir "${OUT_DIR}" \
  report \
  --predictions "${OUT_DIR}/blend/best/oof_predictions.csv"

echo "[$(date -Is)] CNN auxiliary branch done -> ${OUT_DIR}"
