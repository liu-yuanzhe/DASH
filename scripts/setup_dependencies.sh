#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/preflight.sh"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import importlib.util
import os
import subprocess
import sys
import zipfile
from dash_wam.config import paths, ROOT, write_json

p=paths()
def clone(url, revision, directory):
    directory=Path(directory)
    if not directory.exists():
        directory.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone',url,str(directory)],check=True)
        subprocess.run(['git','-C',str(directory),'checkout','--detach',revision],check=True)
    else:
        print(f'Using existing source without modification: {directory}')
    return directory

efficient=clone('https://github.com/jiajun613/Efficient-WAM.git',
                '5851bae882fa95dff80c0d142fe7eb7c3fd7a37a',p['efficient_wam_root'])
robotwin=clone('https://github.com/RoboTwin-Platform/RoboTwin.git',
              'c3ddfa8b97d5519efa828b075999bd0006778e5e',p['robotwin_root'])
if not (robotwin/'task_config/demo_clean.yml').is_file():
    raise SystemExit('Use the pinned RoboTwin revision with task_config/ and script/ interfaces.')
planner=os.environ.get('CUROBO_ROOT',str(ROOT/'third_party/curobo'))
if importlib.util.find_spec('curobo') is None:
    curobo=clone('https://github.com/NVlabs/curobo.git','0a50de1ba72db304195d59d9d0b1ed269696047f',planner)
    subprocess.run([sys.executable,'-m','pip','install','--no-deps','--no-build-isolation','-e',str(curobo)],check=True)

# Apply the two compatibility changes documented by RoboTwin to this environment.
import sapien
import mplib
edits=[(Path(sapien.__file__).parent/'wrapper/urdf_loader.py', [
    ('with open(urdf_file, "r") as f:', 'with open(urdf_file, "r", encoding="utf-8") as f:'),
    ('srdf_file = urdf_file[:-4] + "srdf"','srdf_file = urdf_file[:-4] + ".srdf"')]),
    (Path(mplib.__file__).parent/'planner.py',[
    ('if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:',
     'if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:')])]
for file,replacements in edits:
    if not file.exists():
        raise FileNotFoundError(file)
    old=file.read_text(); new=old
    for before,after in replacements:
        if before not in new and after not in new:
            raise RuntimeError(f'Unsupported dependency source: {file}; inspect the documented patch')
        new=new.replace(before,after)
    if new!=old:
        backup=file.with_suffix(file.suffix+'.dash-backup')
        if not backup.exists(): backup.write_text(old)
        file.write_text(new)

assets=robotwin/'assets'
missing=[name for name in ('objects','background_texture','embodiments')
         if not (assets/name).is_dir() or not any((assets/name).iterdir())]
if missing:
    from huggingface_hub import snapshot_download
    snapshot_download('TianxingChen/RoboTwin2.0',repo_type='dataset',
                      allow_patterns=[name+'.zip' for name in missing],local_dir=str(assets))
    for name in missing:
        with zipfile.ZipFile(assets/f'{name}.zip') as archive:
            for entry in archive.infolist():
                if not (assets/entry.filename).resolve().is_relative_to(assets.resolve()):
                    raise ValueError('Asset archive contains an unsafe path')
            archive.extractall(assets)
    subprocess.run([sys.executable,str(robotwin/'script/update_embodiment_config_path.py')],cwd=robotwin,check=True)
print('External sources, planner and simulator assets ready.')
PY
