"""Read-only checks; no model allocation or simulator construction."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np

from dash_wam.config import paths, model_config, read_yaml, task_names, model_identity


def check(p, stage='assets', imports=True):
    cfg = model_config()
    root, repo, wan = map(Path, (p['robotwin_root'], p['efficient_wam_root'], p['wan_root']))
    required = [root/'task_config/_embodiment_config.yml', root/'task_config/_camera_config.yml',
                root/'description/utils/generate_episode_instructions.py']
    names = task_names('configs/tasks_all.txt')
    if len(names) != 50:
        raise ValueError('The release task list must contain all 50 RoboTwin tasks')
    required += [root/'envs'/f'{name}.py' for name in names]
    required += [root/'task_config'/f'{mode}.yml' for mode in ('demo_clean','demo_randomized')]
    required += [root/'assets/embodiments/aloha-agilex/config.yml']
    for directory in ('objects', 'background_texture'):
        folder = root/'assets'/directory
        if not folder.is_dir() or not any(folder.iterdir()):
            raise FileNotFoundError(f'Missing RoboTwin asset directory: {folder}')
    if stage != 'capture':
        required += [Path(p['checkpoint']), Path(p['action_stats']), wan/'config.json',
                     wan/'Wan2.2_VAE.pth', wan/'models_t5_umt5-xxl-enc-bf16.pth',
                     wan/'google/umt5-xxl/tokenizer_config.json', wan/'google/umt5-xxl/spiece.model']
        package = repo/'inference/robotwin/EfficientWAM'
        required += [package/name for name in ('model_loader.py','preprocess.py',
                     'models/small_wam.py','models/wan_model.py','deploy_policy.yml')]
    if stage in ('calibrate', 'evaluate'):
        required.append(Path(p['calibration_manifest']))
    if stage == 'evaluate':
        required.append(Path(p['calibration_file']))
    missing = [str(f) for f in required if not f.is_file() or f.stat().st_size == 0]
    if missing:
        raise FileNotFoundError('Missing files:\n'+'\n'.join(missing))
    if stage != 'capture':
        stats=json.loads(Path(p['action_stats']).read_text())
        stats=stats.get('robotwin_qpos',stats)
        for key in ('mean','std'):
            values=np.asarray(stats[key])
            if values.shape!=(14,) or not np.isfinite(values).all() or (key=='std' and (values<=0).any()):
                raise ValueError('Invalid 14-dimensional action statistics')
    if p.get('warp_root'):
        sys.path.insert(0,p['warp_root'])
    if imports:
        modules=['torch','numpy','yaml','sapien','warp','mplib','curobo','transforms3d','toppra','open3d']
        if stage!='capture':
            modules += ['torchvision','transformers','flash_attn','einops','ftfy','sentencepiece']
        for name in modules:
            importlib.import_module(name)
        import torch
        import warp
        if warp.__version__ != '1.8.1':
            raise RuntimeError('Use warp-lang==1.8.1 or configure warp_root')
        if torch.cuda.is_initialized():
            raise RuntimeError('Read-only preflight unexpectedly initialized CUDA')
    if stage in ('calibrate','evaluate'):
        from dash_wam.models.efficient_wam import read_observation
        manifest=json.loads(Path(p['calibration_manifest']).read_text())
        if manifest.get('camera_order') != ['head_camera','left_camera','right_camera'] or not manifest.get('cases'):
            raise ValueError('Invalid calibration manifest')
        for record in manifest['cases']:
            read_observation(record,p['calibration_manifest'])
    if stage=='evaluate':
        calibration=json.loads(Path(p['calibration_file']).read_text())
        if calibration.get('identity')!=model_identity(p):
            raise ValueError('Calibration checkpoint/config mismatch; recalibrate')
        from dash_wam.config import sha256
        if calibration.get('manifest_sha256')!=sha256(p['calibration_manifest']):
            raise ValueError('Calibration manifest changed; recalibrate')
        ell=np.asarray(calibration['sensitivity'])
        if ell.shape!=(10,2,2) or not np.isfinite(ell).all() or (ell<0).any():
            raise ValueError('Invalid sensitivity coefficients')
    print(f'PREFLIGHT PASS: {len(names)} tasks, full joint 10 steps, p={cfg["window_size"]}; stage={stage}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths')
    parser.add_argument('--stage',choices=['assets','capture','calibrate','evaluate'],default='assets')
    a=parser.parse_args()
    check(paths(a.paths),a.stage)


if __name__=='__main__':
    main()
