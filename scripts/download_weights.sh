#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/preflight.sh"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download, snapshot_download
from dash_wam.config import paths

p=paths()
for key,name in [('checkpoint','Efficient-WAM_stage3.pt'),('action_stats','Efficient-WAM_action_stats.json')]:
    target=Path(p[key])
    if target.is_file() and target.stat().st_size:
        print(f'Present: {target}'); continue
    source=hf_hub_download('jiajun0613/Efficient-WAM_RoboTwin',f'Efficient-WAM/{name}')
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix(target.suffix+'.download')
    shutil.copyfile(source,tmp); tmp.replace(target)
snapshot_download('Wan-AI/Wan2.2-TI2V-5B',local_dir=p['wan_root'],allow_patterns=[
    'config.json','Wan2.2_VAE.pth','models_t5_umt5-xxl-enc-bf16.pth','google/umt5-xxl/*'])
print('Model assets ready. Full teacher DiT weights are not required.')
PY
