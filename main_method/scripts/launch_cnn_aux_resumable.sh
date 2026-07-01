#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-outputs/course_cnn_aux_v1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA="${DATA:-${ROOT}/../dataset/LSWMD.pkl}"
EPOCHS="${EPOCHS:-6}"
FOLDS="${FOLDS:-all}"
CNN_FLOOR="${CNN_FLOOR:-0.005}"
CNN_CAP="${CNN_CAP:-0.03}"

LOG_DIR="${ROOT}/logs"
RUN_DIR="${ROOT}/run"
mkdir -p "${LOG_DIR}" "${RUN_DIR}"

PID_FILE="${RUN_DIR}/cnn_aux.pid"
LOGPATH_FILE="${RUN_DIR}/cnn_aux.logpath"

if [[ -s "${PID_FILE}" ]]; then
  old_pid="$(cat "${PID_FILE}")"
  if [[ "${old_pid}" =~ ^[0-9]+$ ]] && kill -0 "${old_pid}" 2>/dev/null; then
    echo "CNN auxiliary job is already running: pid=${old_pid}"
    if [[ -s "${LOGPATH_FILE}" ]]; then
      echo "Log: $(cat "${LOGPATH_FILE}")"
    fi
    exit 0
  fi
fi

stamp="$(date +%Y%m%d_%H%M%S)"
log_path="${LOG_DIR}/cnn_aux_${stamp}.log"

setsid env \
  PYTHON_BIN="${PYTHON_BIN}" \
  DATA="${DATA}" \
  EPOCHS="${EPOCHS}" \
  FOLDS="${FOLDS}" \
  CNN_FLOOR="${CNN_FLOOR}" \
  CNN_CAP="${CNN_CAP}" \
  bash -c 'cd "$1" && bash scripts/run_cnn_aux_branch.sh "$2"' \
  _ "${ROOT}" "${OUT_DIR}" >"${log_path}" 2>&1 < /dev/null &

pid="$!"
printf '%s\n' "${pid}" >"${PID_FILE}"
printf '%s\n' "${log_path}" >"${LOGPATH_FILE}"

echo "Started CNN auxiliary job."
echo "PID: ${pid}"
echo "Log: ${log_path}"
echo "Resume by running this script again after interruption."
