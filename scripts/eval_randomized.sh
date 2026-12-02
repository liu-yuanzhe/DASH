#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/preflight.sh"
GPU_IDS="${GPU_IDS:-0,1,2,3,4}"
IFS=',' read -r -a DEVICES <<< "$GPU_IDS"
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m tools.preflight --stage evaluate
CUDA_VISIBLE_DEVICES=$("$PYTHON_BIN" -m dash_wam.gpu_utils --ids "$GPU_IDS" --minimum-free-gib "${MIN_FREE_GIB:-25}")
export CUDA_VISIBLE_DEVICES
ARGS=(--config configs/robotwin_randomized.yaml)
if [[ -n "${OUTPUT_DIR:-}" ]]; then ARGS+=(--output "$OUTPUT_DIR"); fi
if [[ "${RESUME:-0}" == 1 ]]; then
    if [[ -z "${OUTPUT_DIR:-}" ]]; then echo 'RESUME=1 requires OUTPUT_DIR' >&2; exit 2; fi
    ARGS+=(--resume)
fi
exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="${#DEVICES[@]}" \
    --module dash_wam.robotwin.evaluate "${ARGS[@]}" "$@"
