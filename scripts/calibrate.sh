#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/preflight.sh"
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m tools.preflight --stage calibrate
CUDA_VISIBLE_DEVICES=$("$PYTHON_BIN" -m dash_wam.gpu_utils --ids "${GPU_ID:-0}" --minimum-free-gib 25)
export CUDA_VISIBLE_DEVICES
exec "$PYTHON_BIN" -m tools.calibrate "$@"
