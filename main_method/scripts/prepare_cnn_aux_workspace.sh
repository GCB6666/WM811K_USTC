#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_ROOT="${BASE_ROOT:-${ROOT}/outputs/course_strict_holdout_v3}"
OUT_DIR="${1:-outputs/course_cnn_aux_v1}"

cd "$ROOT"

if [[ ! -f "${BASE_ROOT}/split_manifest.json" ]]; then
  echo "Missing base split manifest: ${BASE_ROOT}/split_manifest.json" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
cp -a "${BASE_ROOT}/split_manifest.json" "${OUT_DIR}/split_manifest.json"
rm -rf "${OUT_DIR}/splits"
cp -a "${BASE_ROOT}/splits" "${OUT_DIR}/splits"

mkdir -p "${OUT_DIR}/oof" "${OUT_DIR}/holdout"
for source in \
  geometry_extratrees_f77_fast \
  geometry_lgbm_f77_fast \
  round1_swin_l_224_maxacc_fast_seed42
do
  if [[ ! -d "${BASE_ROOT}/oof/${source}" ]]; then
    echo "Missing base OOF source: ${BASE_ROOT}/oof/${source}" >&2
    exit 1
  fi
  if [[ ! -d "${BASE_ROOT}/holdout/${source}" ]]; then
    echo "Missing base holdout source: ${BASE_ROOT}/holdout/${source}" >&2
    exit 1
  fi
  ln -sfn "${BASE_ROOT}/oof/${source}" "${OUT_DIR}/oof/${source}"
  ln -sfn "${BASE_ROOT}/holdout/${source}" "${OUT_DIR}/holdout/${source}"
done

echo "Prepared CNN auxiliary workspace: ${ROOT}/${OUT_DIR}"
echo "Base predictions are symlinked from: ${BASE_ROOT}"
