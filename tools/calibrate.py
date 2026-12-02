"""Measure and save fixed empirical sensitivity coefficients on one GPU."""
import argparse
import fcntl
import json
import math
from pathlib import Path

import torch

from dash_wam.config import paths, read_yaml, model_args, model_identity, write_json, sha256
from dash_wam.calibration import measure
from dash_wam.models.efficient_wam import load, prepare, read_observation, schedule, Velocity


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths')
    a=parser.parse_args()
    p=paths(a.paths); cfg=read_yaml('configs/calibration.yaml')
    if not math.isfinite(cfg['probe_magnitude']) or cfg['probe_magnitude']<=0 or not math.isfinite(cfg['safety_factor']) or cfg['safety_factor']<1:
        raise ValueError('Invalid calibration probe magnitude or safety factor')
    output=Path(p['calibration_file']); output.parent.mkdir(parents=True,exist_ok=True)
    lock=output.with_suffix('.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity=model_identity(p)
    manifest_hash=sha256(p['calibration_manifest'])
    if output.exists():
        old=json.loads(output.read_text())
        if old['identity']!=identity or old['settings']!=cfg or old['manifest_sha256']!=manifest_hash:
            raise ValueError('Existing calibration is incompatible; choose a new calibration_file')
        print(f'Existing calibration verified: {output}'); return
    manifest=json.loads(Path(p['calibration_manifest']).read_text())
    if manifest['settings']!=cfg:
        raise ValueError('Captured observations use different calibration settings')
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Calibration requires exactly one visible GPU')
    torch.cuda.set_device(0)
    _,runner,_=load(model_args(p),torch.device('cuda',0))
    sigmas,deltas=schedule(runner)
    coefficients=[]; records=[]
    for i,row in enumerate(manifest['cases']):
        observation=read_observation(row,p['calibration_manifest'])
        c=prepare(runner,observation,row['instruction'],cfg['noise_seed']+i,cache_text=False)
        velocity=Velocity(runner.model,c,runner.video_scheduler.timesteps)
        ell,record=measure(velocity,c,deltas,cfg['probe_seed']+i,cfg['probe_magnitude'])
        coefficients.append(ell); records.append(dict(case=row,**record))
    sensitivity=torch.stack(coefficients).amax(0)*cfg['safety_factor']
    write_json(output,dict(status='empirical_not_certified',identity=identity,
                          settings=cfg,manifest_sha256=manifest_hash,sigmas=sigmas.tolist(),
                          sensitivity=sensitivity.cpu().tolist(),cases=records))
    print(f'DONE: {output}')


if __name__=='__main__':
    main()
