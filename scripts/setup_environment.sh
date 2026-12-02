#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${DASH_ENV:-$ROOT/.venv}"
"${PYTHON_BOOTSTRAP:-python3.10}" -m venv "$ENV_DIR"
PY="$ENV_DIR/bin/python"
"$PY" -m pip install --upgrade pip wheel 'setuptools==80.9.0' packaging ninja setuptools-scm
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cu126 \
    torch==2.7.1 torchvision==0.22.1
"$PY" -m pip install \
    'numpy==1.26.4' 'transformers==5.0.0rc0' 'einops==0.8.1' \
    'huggingface-hub>=1.0,<2' 'opencv-python==4.11.0.86' \
    'sapien==3.0.0b1' 'warp-lang==1.8.1' 'mplib==0.2.1' \
    'scipy==1.15.3' 'transforms3d==0.4.2' 'gymnasium==0.29.1' \
    'trimesh==4.4.3' 'open3d==0.18.0' 'zarr<3' \
    sentencepiece ftfy safetensors PyYAML Pillow imageio h5py toppra \
    'pyglet<2' termcolor av matplotlib loguru tqdm psutil rich \
    'yourdfpy==0.0.60' 'lxml' 'omegaconf' 'pybind11' \
    'numpy-quaternion==2024.0.13' networkx importlib_resources 'scikit-image==0.25.2'
if [[ -n "${FLASH_ATTN_WHEEL:-}" ]]; then
    "$PY" -m pip install --no-deps "$FLASH_ATTN_WHEEL"
else
    "$PY" -m pip install 'flash-attn==2.8.3' --no-build-isolation
fi
"$PY" -m pip install --no-deps -e "$ROOT"
echo "Environment ready: $ENV_DIR"
echo 'Next: setup_dependencies.sh (simulator source, planner, and assets).'
