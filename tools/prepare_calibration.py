"""Capture fixed calibration episodes, separate from evaluation episode seeds."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from dash_wam.config import paths, read_yaml, write_json, sha256
from dash_wam.gpu_utils import initialize_warp
from dash_wam.robotwin.policy import activate_robotwin, scene_args, make_env, setup_scene, instruction_for


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths')
    a=parser.parse_args()
    p=paths(a.paths)
    cfg=read_yaml('configs/calibration.yaml')
    target=Path(p['calibration_manifest']); target.parent.mkdir(parents=True,exist_ok=True)
    lock=(target.parent/'.capture.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if target.exists():
        saved=json.loads(target.read_text())
        if saved['settings']!=cfg:
            raise ValueError('Existing calibration settings differ; choose a new data directory')
        from dash_wam.models.efficient_wam import read_observation
        for row in saved['cases']:
            read_observation(row,target)
        print(f'Existing calibration observations verified: {target}'); return
    activate_robotwin(p)
    initialize_warp(1)
    from envs.utils.create_actor import UnStableError
    rows=[]
    for i,task in enumerate(cfg['tasks']):
        record_path=target.parent/f'{task}.json'
        if record_path.exists():
            row=json.loads(record_path.read_text())
            if row['settings']!=cfg:
                raise ValueError('Partial capture settings differ')
            from dash_wam.models.efficient_wam import read_observation
            read_observation(row,target); rows.append(row); continue
        env=make_env(task)
        args=scene_args(p,task,cfg['task_config'],target.parent/'scratch'/task)
        for attempt in range(cfg['max_scene_attempts']):
            seed=cfg['scene_seed']+i*cfg['seed_stride']+attempt
            try:
                setup_scene(env,args,seed,0)
                info=env.play_once()
                feasible=bool(env.plan_success and env.check_success())
            except UnStableError:
                feasible=False
            finally:
                env.close_env()
            if not feasible:
                continue
            try:
                setup_scene(env,args,seed,0)
                obs=env.get_obs()
                instruction=instruction_for(task,info,seed)
                rgb=np.stack([obs['observation'][n]['rgb'] for n in ('head_camera','left_camera','right_camera')])
                qpos=np.asarray(obs['joint_action']['vector']).copy()
            except UnStableError:
                continue
            finally:
                env.close_env()
            break
        else:
            raise RuntimeError(f'No feasible calibration scene for {task}')
        array=target.parent/f'{task}.npz'
        np.savez_compressed(array,rgb=rgb,qpos=qpos)
        row=dict(task=task,scene_seed=seed,task_config=cfg['task_config'],instruction=instruction,
                 npz=array.name,sha256=sha256(array),settings=cfg,expert_checked=True)
        write_json(record_path,row); rows.append(row)
        print(f'Captured calibration {i+1}/{len(cfg["tasks"])}: {task}, seed={seed}',flush=True)
    write_json(target,dict(settings=cfg,camera_order=['head_camera','left_camera','right_camera'],cases=rows))
    print(f'DONE: {target}')


if __name__=='__main__':
    main()
