#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA="${DATA:-${ROOT}/../dataset/LSWMD.pkl}"

cd "$ROOT"

"${PYTHON_BIN}" scripts/train.py --config configs/swin_large_224_maxacc.yaml

"${PYTHON_BIN}" scripts/train_geometric_calibrator.py \
  --data "${DATA}" \
  --out-dir outputs/geometric_calibrator_split42 \
  --n-jobs 32 \
  --forest-jobs -1 \
  --trees 800 \
  --val-ratio 0.1 \
  --seed 42

for split in val test; do
  "${PYTHON_BIN}" scripts/evaluate_ensemble.py \
    --checkpoints outputs/swin_large_224_maxacc/best.pth \
    --data "${DATA}" \
    --split "${split}" \
    --out-dir outputs/prob_cache/swin_large_224_maxacc \
    --batch-size 32 \
    --workers 16 \
    --tta 8

  "${PYTHON_BIN}" scripts/evaluate_ensemble.py \
    --geometric-calibrator \
      outputs/geometric_calibrator_split42/geometric_calibrator.pkl \
    --data "${DATA}" \
    --split "${split}" \
    --out-dir outputs/prob_cache/geometric_split42 \
    --geometric-jobs 32
done

"${PYTHON_BIN}" scripts/fuse_prediction_csvs.py \
  --val-predictions \
    swin=outputs/prob_cache/swin_large_224_maxacc/val/predictions.csv \
    geo=outputs/prob_cache/geometric_split42/val/predictions.csv \
  --test-predictions \
    swin=outputs/prob_cache/swin_large_224_maxacc/test/predictions.csv \
    geo=outputs/prob_cache/geometric_split42/test/predictions.csv \
  --out-dir outputs/fusion_swin_geo_accuracy_grid_temp \
  --metric accuracy \
  --weight-grid-steps 1001 \
  --weight-samples 0 \
  --calibrate-temperature \
  --seed 42

echo "Official-split Swin + geometry reproduction completed."
