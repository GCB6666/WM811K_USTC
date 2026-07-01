#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUT_DIR="${1:-outputs/course_strict_holdout_v3}"
DATA="${DATA:-${ROOT}/../dataset/LSWMD.pkl}"

cd "$ROOT"

echo "[$(date -Is)] strict split -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py --out-dir "${OUT_DIR}" split --data "${DATA}" --folds 5 --seed 20260617 --split-mode group --holdout-ratio 0.2

echo "[$(date -Is)] geometry OOF + sealed holdout prediction -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py --out-dir "${OUT_DIR}" geometry-oof --data "${DATA}" --model-kinds lightgbm,extra_trees --folds all --seed 42

echo "[$(date -Is)] train dev OOF models -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py --out-dir "${OUT_DIR}" train --model-keys main --seeds 42 --folds all --round 1 --epochs 16

echo "[$(date -Is)] predict dev OOF -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py --out-dir "${OUT_DIR}" predict-oof --model-keys main --seeds 42 --folds all --round 1 --tta 1

echo "[$(date -Is)] predict sealed holdout -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py --out-dir "${OUT_DIR}" predict-holdout --model-keys main --seeds 42 --folds all --round 1 --tta 1

echo "[$(date -Is)] tune on OOF and apply locked decision once to holdout -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py --out-dir "${OUT_DIR}" blend --sources all --accuracy-floor 0.98 --apply-holdout

echo "[$(date -Is)] save OOF tuning report -> ${OUT_DIR}"
"${PYTHON_BIN}" scripts/course_max_macro_pipeline.py --out-dir "${OUT_DIR}" report --predictions "${OUT_DIR}/blend/best/oof_predictions.csv"

echo "[$(date -Is)] strict holdout pipeline done -> ${OUT_DIR}"
