#!/usr/bin/env bash
set -euo pipefail
DASH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$DASH_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo 'Set PYTHON_BIN to your environment Python, or run scripts/setup_environment.sh.' >&2
    exit 2
fi
export PYTHONPATH="$DASH_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$DASH_ROOT"
WARP_RUNTIME=$("$PYTHON_BIN" -c 'from dash_wam.config import paths; print(paths()["warp_root"])')
if [[ -n "$WARP_RUNTIME" ]]; then export PYTHONPATH="$WARP_RUNTIME:$PYTHONPATH"; fi
ENV_PREFIX=$("$PYTHON_BIN" -c 'import sys; print(sys.prefix)')
export LD_LIBRARY_PATH="$ENV_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m tools.preflight "$@"
fi
