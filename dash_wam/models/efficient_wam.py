"""Full-resolution exported-stage3 loading and the original Efficient-WAM schedule.

Construct architecture directly, then strict-load the complete exported state.
The original loader first slices a 5B teacher; that initialization is unnecessary
when every model parameter is overwritten by a complete stage3 checkpoint.
"""
import copy
import importlib
import importlib.util
import json
import sys
import types
from types import SimpleNamespace
from pathlib import Path

import torch
from ..numerics import Layout

PACKAGE = '_dash_efficient_wam'


def modules(repo):
    root = Path(repo) / 'inference/robotwin/EfficientWAM'
    if PACKAGE not in sys.modules:
        module = types.ModuleType(PACKAGE)
        module.__path__ = [str(root)]
        module.__file__ = str(root / '__init__.py')
        sys.modules[PACKAGE] = module
    elif Path(sys.modules[PACKAGE].__file__).resolve().parent != root.resolve():
        raise ValueError('Two Efficient-WAM repositories cannot share one process')
    # L40S uses FA2. Pin backend consistently for all methods and ranks.
    attention = importlib.import_module(PACKAGE + '.third_party.wan.modules.attention')
    if not attention.FLASH_ATTN_2_AVAILABLE:
        raise RuntimeError('flash-attn 2 is required for the DASH attention backend')
    attention.FLASH_ATTN_3_AVAILABLE = False
    return importlib.import_module(PACKAGE + '.model_loader')


def validate_checkpoint(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get('config'), dict) or not isinstance(payload.get('model'), dict):
        raise ValueError('Require an exported stage3 checkpoint containing model and config')
    cfg = payload['config']
    model = cfg.get('model', {})
    if model.get('compact_wan', {}).get('future_video_size'):
        raise ValueError('RT/multiscale checkpoint rejected: select Efficient-WAM/Efficient-WAM_stage3.pt')
    ae = model.get('action_expert', {})
    if (ae.get('action_dim'), ae.get('state_dim'), ae.get('chunk_size')) != (14, 14, 16):
        raise ValueError('Require RoboTwin stage3 with action/state=14 and chunk_size=16')
    return cfg


def load(a, device, with_encoders=True):
    loader = modules(a.repo)
    payload = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    saved = validate_checkpoint(payload)
    cfg = loader.load_deploy_config(str(a.repo / 'inference/robotwin/EfficientWAM/deploy_policy.yml'))
    cfg['model'] = copy.deepcopy(saved['model'])
    cfg['model']['compact_wan']['future_video_size'] = None
    cfg['common'] = dict(num_video_frames=8, video_height=384, video_width=320)
    cfg['checkpoint_path'] = str(a.checkpoint.resolve())
    cfg['action_normalization'] = dict(enabled=True, type='mean_std', stats_path=str(a.action_stats.resolve()))
    cfg['inference'] = dict(num_inference_steps=10, video_refresh_steps=list(range(10)),
                            save_predicted_video=False, video_stop_cosine_threshold=None,
                            action_skip_cosine_threshold=None, teacache=dict(enabled=False))
    cfg = loader._with_wan_runtime_paths(cfg, str(a.wan_root.resolve()))
    loader._validate_model_config(cfg, saved)
    compact_module = importlib.import_module(PACKAGE + '.models.compact_wan')
    wan_module = importlib.import_module(PACKAGE + '.models.wan_model')
    wc = cfg['model']['compact_wan']
    compact_cfg = compact_module.CompactWANConfig(
        **{k: wc[k] for k in ('checkpoint_path', 'vae_path', 'config_path',
                              'dim', 'ffn_dim', 'num_heads', 'num_layers')},
        precision=wc.get('precision', 'bfloat16'), head_dim=wc.get('head_dim', 128),
        future_video_size=None)
    if compact_cfg.precision != 'bfloat16':
        raise ValueError('This adapter requires the native BF16 video expert')
    architecture = {k: v for k, v in json.loads((a.wan_root / 'config.json').read_text()).items()
                    if not k.startswith('_')}
    architecture.update(compact_cfg.to_wan_model_config())
    video = wan_module.WanVideoModel(architecture, str(a.wan_root / 'Wan2.2_VAE.pth'),
                                    device=str(device), precision=compact_cfg.precision)
    compact = compact_module.CompactWANModel(compact_cfg, video)
    ae = cfg['model']['action_expert']
    model_cfg = loader.SmallWAMActionConfig(compact_wan=compact_cfg, action_dim=ae['action_dim'],
        state_dim=ae['state_dim'], chunk_size=ae['chunk_size'], ae_dim=ae['dim'],
        ae_ffn_dim=ae['ffn_dim'], ae_num_layers=ae['num_layers'], wan_frozen=True)
    model = loader.SmallWAMActionModel(model_cfg, compact)
    model.load_state_dict(payload['model'], strict=True)
    model.to(device).eval().requires_grad_(False)
    model.configure_teacache(enabled=False, num_steps=10)
    if next(model.action_expert.parameters()).dtype != torch.float32:
        raise TypeError('Adapter expects the native FP32 action expert and BF16 video expert')
    del payload
    if not with_encoders:
        # Workers only evaluate positions; remove the unused VAE object.
        model.compact_wan.video_model.vae = None
        return model, None, cfg
    normalizer = loader.RoboTwinQposNormalizer.from_config(cfg['action_normalization'])
    runtime = SimpleNamespace(
        model=model, t5_encoder=loader._build_t5_encoder(cfg, str(device)),
        action_normalizer=normalizer, device=str(device), num_video_frames=8,
        video_size=(384, 320),
        scene_prefix='The whole scene is in a realistic, industrial art style with three views: '
                     'a fixed rear camera, a movable left arm camera, and a movable right arm camera. '
                     'The aloha robot is currently performing the following task: ')
    return model, Runner(runtime), cfg


def schedule(runner):
    va, ac = runner.video_scheduler, runner.action_scheduler
    if len(va.sigmas) != 10 or not torch.equal(va.sigmas, ac.sigmas):
        raise ValueError('Full prediction requires matching 10-step video/action schedules')
    sigmas = torch.cat((va.sigmas.cpu(), torch.zeros(1)))
    # Original scheduler uses CPU FP32 scalar deltas, including terminal sigma=0.
    return sigmas, sigmas.diff()


class Runner:
    """Condition preparation only; DASH owns all sampling and control logic."""
    def __init__(self, runtime):
        self.runtime = runtime
        self.model = runtime.model
        self.device = runtime.device
        self.instruction = None
        self.text = None
        fm = importlib.import_module(PACKAGE + '.third_party.wan.utils.fm')
        self.video_scheduler = fm.FlowMatchScheduler(shift=5., sigma_min=0., extra_one_step=True)
        self.video_scheduler.set_timesteps(10, training=False)
        self.action_scheduler = self.video_scheduler

    def reset(self):
        self.instruction = self.text = None

    def context(self, instruction, cache=True):
        if self.text is None or instruction != self.instruction or not cache:
            text = self.runtime.t5_encoder([self.runtime.scene_prefix + instruction], self.device)
            if isinstance(text, torch.Tensor):
                if text.ndim != 3 or text.shape[0] != 1:
                    raise ValueError('Expected T5 output [1, sequence, channels]')
                text = [text[0]]
            if not isinstance(text, list) or len(text) != 1:
                raise ValueError('Expected one instruction embedding')
            self.text = text[0].to(self.device, dtype=torch.bfloat16)
            self.instruction = instruction
        return self.text


@torch.inference_mode()
def prepare(runner, observation, instruction, seed, cache_text=True):
    import numpy as np
    rgb = observation['observation']
    for name in ('head_camera', 'left_camera', 'right_camera'):
        image = np.asarray(rgb[name]['rgb'])
        if image.shape != (240, 320, 3) or image.dtype != np.uint8:
            raise ValueError(f'{name}: expected uint8 RGB [240, 320, 3]')
    state = np.asarray(observation['joint_action']['vector'])
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError('Expected finite qpos[14]')
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('Missing instruction')
    preprocess = importlib.import_module(PACKAGE + '.preprocess').preprocess_robotwin_observation
    processed = preprocess(observation, target_size=(384, 320))
    context = runner.context(instruction, cache_text)
    device = torch.device(runner.device)
    dtype = runner.model.compact_wan.video_model.precision
    first = processed['first_frame'].to(device, dtype=dtype)
    condition_latent = runner.model.compact_wan.encode_video((first*2-1).unsqueeze(2))
    _, channels, _, height, width = condition_latent.shape
    # Preserve the native noise draw order and BF16 first video evaluation.
    with torch.random.fork_rng(devices=[device]):
        torch.cuda.manual_seed(seed)
        video = torch.randn((1, channels, 3, height, width), device=device, dtype=dtype)
        video[:, :, :1] = condition_latent
        action = torch.randn((1, 16, 14), device=device, dtype=torch.float32)
    layout = Layout(tuple(video.shape), tuple(action.shape))
    initial = layout.pack(video, action)
    # Native Euler restores the unrounded FP32 observed latent after every step.
    layout.unpack(initial)[0][:, :, :1].copy_(condition_latent.float())
    qpos = runner.runtime.action_normalizer.normalize(processed['state'].to(device))
    return dict(layout=layout, initial=initial, state=qpos, context=context,
                processed=processed, free=layout.mask(device))


def read_observation(record, manifest):
    import numpy as np
    from ..config import sha256
    path = Path(record['npz'])
    if not path.is_absolute():
        path = Path(manifest).parent / path
    if sha256(path) != record['sha256']:
        raise ValueError(f'Calibration observation checksum mismatch: {path}')
    with np.load(path, allow_pickle=False) as data:
        rgb, qpos = data['rgb'].copy(), data['qpos'].copy()
    if rgb.shape != (3, 240, 320, 3):
        raise ValueError('Invalid calibration camera array')
    return dict(observation={name: dict(rgb=rgb[i]) for i, name in enumerate(
        ('head_camera', 'left_camera', 'right_camera'))}, joint_action=dict(vector=qpos))


class Velocity:
    def __init__(self, model, condition, timesteps):
        self.model, self.condition = model, condition
        self.timesteps = timesteps.cpu()

    @torch.inference_mode()
    def __call__(self, index, x):
        c = self.condition
        video, action = c['layout'].unpack(x)
        dtype = self.model.compact_wan.video_model.precision
        # Original first video state is BF16; subsequent Euler states are FP32.
        if index == 0:
            video = video.to(dtype)
        t = self.timesteps[index].to(x.device).reshape(1)
        batch = dict(video_latent=video, noisy_actions=action, initial_state=c['state'],
                     video_t=t.to(dtype), action_t=t.float(), text_embeddings=[c['context']])
        self.model.reset_latency_profile()
        out = self.model(batch)
        self.model.consume_latency_profile()  # Prevent CUDA event accumulation outside native runner.
        if out['video_pred'].dtype != torch.float32 or out['action_pred'].dtype != torch.float32:
            raise TypeError('Native output dtype changed; revalidate Euler rounding before inference')
        return c['layout'].pack(out['video_pred'], out['action_pred']) * c['free']

