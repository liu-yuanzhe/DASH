"""Full-task RoboTwin evaluation with persistent DASH GPU workers."""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import importlib
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from ..config import paths, model_config, model_args, model_identity, read_yaml, task_names, write_json, sha256, ROOT
from ..distributed import Pool
from ..gpu_utils import initialize_warp
from ..models.efficient_wam import load, PACKAGE
from .policy import Policy, activate_robotwin, scene_args, make_env, setup_scene, instruction_for, eval as policy_step
from .results import summarize


def run_task(p, cfg, task, policy, output, existing, calibration_cases):
    """Admit expert-feasible seeds; never discard completed policy failures."""
    from envs.utils.create_actor import UnStableError
    directory=Path(output)/task
    directory.mkdir(parents=True,exist_ok=True)
    previous=sorted([r for r in existing if r['task']==task],key=lambda r:r['episode'])
    if [r['episode'] for r in previous] != list(range(len(previous))):
        raise ValueError(f'Non-contiguous saved episodes for {task}')
    seed=previous[-1]['scene_seed']+1 if previous else 100000*(1+cfg['seed'])
    env=make_env(task)
    args=scene_args(p,task,cfg['task_config'],directory/'scratch')
    forbidden={(r['task'],r['task_config'],int(r['scene_seed'])) for r in calibration_cases}
    completed=[]
    for episode in range(len(previous),cfg['episodes_per_task']):
        rejected=[]
        for attempt in range(cfg['max_scene_attempts_per_episode']):
            if (task,cfg['task_config'],seed) in forbidden:
                raise ValueError('Evaluation overlaps a calibration episode; select a different evaluation seed')
            try:
                setup_scene(env,args,seed,episode)
                info=env.play_once()
                feasible=bool(env.plan_success and env.check_success())
            except UnStableError:
                feasible=False
            finally:
                env.close_env()
            if not feasible:
                rejected.append(dict(seed=seed,reason='expert_infeasible_or_unstable'))
                seed+=1
                continue
            try:
                setup_scene(env,args,seed,episode)
            except UnStableError:
                env.close_env()
                rejected.append(dict(seed=seed,reason='unstable_rollout_initialization'))
                seed+=1
                continue
            break
        else:
            write_json(directory/'scene_failure.json',dict(episode=episode,rejected=rejected))
            raise RuntimeError(f'{task}: scene-attempt limit exhausted; evaluation stopped')
        try:
            instruction=instruction_for(task,info,seed,cfg['instruction_type'])
            env.set_instruction(instruction=instruction)
            policy.reset(seed=seed*10000)
            start=time.perf_counter()
            while env.take_action_cnt < env.step_lim and not env.eval_success:
                count=env.take_action_cnt
                policy_step(env,policy,env.get_obs())
                if env.take_action_cnt<=count and not env.eval_success:
                    raise RuntimeError('Robot action counter did not advance')
            record=dict(task=task,task_config=cfg['task_config'],episode=episode,scene_seed=seed,
                        instruction=instruction,success=bool(env.eval_success),
                        action_steps=int(env.take_action_cnt),wall_seconds=time.perf_counter()-start,
                        rejected_seeds=rejected,queries=policy.records)
            # Commit only complete episodes. Interrupted episodes are replayed on resume.
            write_json(directory/f'episode_{episode:04d}.json',record)
            completed.append(record)
        finally:
            env.close_env(clear_cache=True)
        print(f'{task} [{episode+1}/{cfg["episodes_per_task"]}]: success={record["success"]}; '
              f'queries={len(record["queries"])}',flush=True)
        yield record
        seed+=1


def evaluate(p, cfg, settings, runner, pool, output, resume):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    lock=(output/'.run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    calibration_path=Path(p['calibration_file'])
    calibration=json.loads(calibration_path.read_text())
    identity=model_identity(p)
    if calibration['identity']!=identity or calibration['manifest_sha256']!=sha256(p['calibration_manifest']):
        raise ValueError('Calibration inputs or model identity changed; recalibrate')
    names=task_names(cfg['tasks_file'])
    sources={str(f.relative_to(ROOT)):sha256(f) for folder in ('dash_wam','tools')
             for f in (ROOT/folder).rglob('*.py')}
    simulator_sources={str(f.relative_to(Path(p['robotwin_root']))):sha256(f)
                       for folder in ('envs','description/utils','task_config')
                       for f in (Path(p['robotwin_root'])/folder).rglob('*')
                       if f.is_file() and f.suffix in ('.py','.yml')}
    protocol=dict(model=identity,inference=settings,evaluation=cfg,tasks=names,
                  calibration_sha256=sha256(calibration_path),sources=sources,
                  simulator_sources=simulator_sources,world_size=pool.world,
                  devices=[torch.cuda.get_device_name(i) for i in range(pool.world)],
                  gpu_uuids=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,
                  cuda=torch.version.cuda)
    protocol_file=output/'protocol.json'
    if protocol_file.exists():
        if not resume or json.loads(protocol_file.read_text())!=protocol:
            raise ValueError('Existing run requires --resume with identical code, configuration and devices')
    else:
        if resume or any(output.glob('*/episode_*.json')):
            raise ValueError('Cannot resume without a matching protocol')
        write_json(protocol_file,protocol)
    records=[json.loads(f.read_text()) for task in names for f in sorted((output/task).glob('episode_*.json'))]
    for record in records:
        if record['task_config']!=cfg['task_config'] or record['episode']>=cfg['episodes_per_task']:
            raise ValueError('Saved episode does not match this evaluation')
    sensitivity=torch.tensor(calibration['sensitivity'],device=pool.device,dtype=torch.float64)
    policy=Policy(runner,pool,sensitivity,settings)
    activate_robotwin(p)
    initialize_warp(pool.world)
    manifest=json.loads(Path(p['calibration_manifest']).read_text())
    try:
        write_json(output/'status.json',dict(status='RUNNING'))
        summarize(output,names,cfg['episodes_per_task'],records)
        for index,task in enumerate(names):
            if sum(r['task']==task for r in records)==cfg['episodes_per_task']:
                continue
            print(f'[{index+1}/{len(names)}] Starting {task}',flush=True)
            for record in run_task(p,cfg,task,policy,output,records,manifest['cases']):
                records.append(record)
                summarize(output,names,cfg['episodes_per_task'],records)
        write_json(output/'status.json',dict(status='COMPLETE',episodes=len(records)))
        print(f'DONE: {output}/summary.md',flush=True)
    except BaseException as exc:
        write_json(output/'status.json',dict(status='FAILED',error=repr(exc)))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths')
    parser.add_argument('--config',required=True)
    parser.add_argument('--output')
    parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    p=paths(a.paths); cfg=read_yaml(a.config); settings=model_config()
    if cfg['task_config'] not in ('demo_clean','demo_randomized') or cfg['instruction_type'] not in ('seen','unseen'):
        raise ValueError('Unsupported evaluation configuration')
    if 'EPISODES' in os.environ:
        cfg['episodes_per_task']=int(os.environ['EPISODES'])
    if 'SEED' in os.environ:
        cfg['seed']=int(os.environ['SEED'])
    if min(cfg['episodes_per_task'],cfg['max_scene_attempts_per_episode'])<1 or cfg['seed']<0:
        raise ValueError('Invalid episode/seed settings')
    if len(task_names(cfg['tasks_file']))!=50:
        raise ValueError('Formal entry requires the full 50-task list')
    rank=int(os.environ.get('LOCAL_RANK','0'))
    device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',device_id=device,timeout=timedelta(hours=2))
    pool=None
    try:
        for owner in range(dist.get_world_size()):
            if rank==owner:
                model,runner,_=load(model_args(p),device,with_encoders=rank==0)
            dist.barrier()
        fm=importlib.import_module(PACKAGE+'.third_party.wan.utils.fm')
        scheduler=fm.FlowMatchScheduler(shift=5.,sigma_min=0.,extra_one_step=True)
        scheduler.set_timesteps(10,training=False)
        pool=Pool(model,scheduler.timesteps,device)
        if rank:
            pool.serve()
        else:
            stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            output=a.output or str(Path(p['output_root'])/f'{cfg["task_config"]}_{stamp}_{os.getpid()}')
            output=str(Path(output).resolve())
            evaluate(p,cfg,settings,runner,pool,output,a.resume)
            pool.command(('stop',None))
    finally:
        # On errors torchrun terminates peer ranks; do not enter a new collective.
        dist.destroy_process_group()


if __name__=='__main__':
    main()
