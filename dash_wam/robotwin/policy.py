"""Efficient-WAM + DASH policy and RoboTwin environment helpers."""
import importlib
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import yaml

from ..models.efficient_wam import prepare, schedule
from ..sampler import sample


def activate_robotwin(paths):
    root = Path(paths['robotwin_root'])
    if paths.get('warp_root'):
        sys.path.insert(0, paths['warp_root'])
    # The simulator resolves its assets relative to its own repository.
    os.chdir(root)
    sys.path[:0] = [str(root), str(root/'script'), str(root/'description/utils')]


def scene_args(paths, task, task_config, scratch):
    root = Path(paths['robotwin_root'])
    cfg = yaml.safe_load((root/'task_config'/f'{task_config}.yml').read_text())
    if cfg.get('embodiment') != ['aloha-agilex']:
        raise ValueError('Efficient-WAM checkpoint requires the aloha-agilex embodiment')
    embodiments = yaml.safe_load((root/'task_config/_embodiment_config.yml').read_text())
    robot = root / embodiments['aloha-agilex']['file_path']
    robot_cfg = yaml.safe_load((robot/'config.yml').read_text())
    cameras = yaml.safe_load((root/'task_config/_camera_config.yml').read_text())
    head = cameras[cfg['camera']['head_camera_type']]
    wrist = cameras[cfg['camera']['wrist_camera_type']]
    if (head['h'], head['w'], wrist['h'], wrist['w']) != (240, 320, 240, 320):
        raise ValueError('This checkpoint requires 240x320 head and wrist observations')
    cfg.update(task_name=task, task_config=task_config, policy_name='dash_wam.robotwin.policy',
               head_camera_h=head['h'], head_camera_w=head['w'],
               left_robot_file=str(robot), right_robot_file=str(robot),
               left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
               dual_arm_embodied=True, embodiment_name='aloha-agilex',
               eval_mode=True, eval_video_log=False, render_freq=0, need_plan=True,
               save_data=False, collect_data=False, save_path=str(scratch))
    return cfg


def make_env(task):
    return getattr(importlib.import_module('envs.' + task), task)()


def setup_scene(env, args, seed, episode):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.setup_demo(now_ep_num=episode, seed=seed, is_test=True, **args)
    render_device = env.scene.render_system.device
    if render_device.cuda_id != 0:
        raise RuntimeError(f'Renderer must use rank-0 CUDA device, got {render_device}')


def instruction_for(task, info, seed, instruction_type='unseen'):
    from generate_episode_instructions import generate_episode_descriptions
    state = np.random.get_state()
    python_state = random.getstate()
    try:
        np.random.seed(seed)
        random.seed(seed)
        descriptions = generate_episode_descriptions(task, [info['info']], 100)
        choices = descriptions[0][instruction_type]
        if not choices:
            raise ValueError(f'No {instruction_type} instruction for {task}')
        return str(np.random.choice(choices))
    finally:
        np.random.set_state(state)
        random.setstate(python_state)


class Policy:
    def __init__(self, runner, pool, sensitivity, cfg):
        self.runner, self.pool, self.sensitivity, self.cfg = runner, pool, sensitivity, cfg
        self.device = pool.device
        self.sigmas, self.deltas = schedule(runner)
        self.warmed = False
        self.reset()

    def reset(self, seed=0):
        self.runner.reset()
        self.seed, self.chunk = int(seed), 0
        self.records = []

    def solve(self, condition):
        self.pool.condition(condition)
        result = sample(condition['initial'].clone(), self.deltas, condition['layout'],
                        self.pool.evaluate, self.sensitivity,
                        window=self.cfg['window_size'], epsilon=self.cfg['epsilon_action'],
                        max_rounds=self.cfg['max_rounds'])
        if sum(self.pool.per_rank) != self.pool.nfe:
            raise RuntimeError('Inconsistent distributed NFE accounting')
        return result

    @torch.inference_mode()
    def predict(self, observation, instruction):
        seed = self.seed + self.chunk
        if not self.warmed:
            for _ in range(self.cfg['warmup_queries']):
                c = prepare(self.runner, observation, instruction, seed, self.cfg['cache_text'])
                self.solve(c)
            self.runner.reset()
            torch.cuda.synchronize(self.device)
            self.warmed = True
        torch.cuda.synchronize(self.device)
        policy_start = time.perf_counter()
        c = prepare(self.runner, observation, instruction, seed, self.cfg['cache_text'])
        torch.cuda.synchronize(self.device)
        solver_start = time.perf_counter()
        result = self.solve(c)
        torch.cuda.synchronize(self.device)
        solver_ms = (time.perf_counter()-solver_start)*1000
        _, normalized = c['layout'].unpack(result['states'][-1])
        actions = self.runner.runtime.action_normalizer.denormalize(normalized).squeeze(0).cpu().numpy()
        torch.cuda.synchronize(self.device)
        policy_ms = (time.perf_counter()-policy_start)*1000
        if actions.shape != (16, 14) or not np.isfinite(actions).all():
            raise FloatingPointError('Invalid action output')
        record = dict(chunk=self.chunk, noise_seed=seed, solver_ms=solver_ms, policy_ms=policy_ms,
                      nfe=self.pool.nfe, batches=self.pool.batches, per_rank_nfe=list(self.pool.per_rank),
                      anchor_nfe=result['anchor_nfe'], strides=result['strides'],
                      estimated_contribution=result['indicator'])
        self.records.append(record)
        self.chunk += 1
        return actions


def get_model(usr_args):
    # Distributed ownership is established by the evaluation launcher.
    policy = usr_args.get('dash_policy')
    if not isinstance(policy, Policy):
        raise RuntimeError('Launch with scripts/eval_clean.sh or scripts/eval_randomized.sh')
    return policy


def eval(TASK_ENV, model, observation):
    actions = model.predict(observation, TASK_ENV.get_instruction())
    for action in actions:
        if TASK_ENV.take_action_cnt >= TASK_ENV.step_lim or TASK_ENV.eval_success:
            break
        TASK_ENV.take_action(action, action_type='qpos')


def reset_model(model):
    model.reset()
