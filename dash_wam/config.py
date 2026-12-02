"""Portable paths, validated inference settings, and atomic metadata writes."""
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]


def resolve(value):
    path = Path(os.path.expandvars(str(value))).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def read_yaml(path):
    value = yaml.safe_load(resolve(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Expected a YAML mapping: {path}')
    return value


def paths(filename=None):
    filename = filename or os.environ.get('DASH_PATHS') or (
        'configs/paths.yaml' if (ROOT/'configs/paths.yaml').exists() else 'configs/paths.example.yaml')
    cfg = read_yaml(filename)
    required = ('efficient_wam_root', 'robotwin_root', 'checkpoint', 'action_stats',
                'wan_root', 'calibration_manifest', 'calibration_file', 'output_root')
    for key in required:
        value = os.environ.get('DASH_' + key.upper(), cfg.get(key))
        if not value:
            raise ValueError(f'Missing path setting: {key}')
        cfg[key] = str(resolve(value))
    warp = os.environ.get('DASH_WARP_ROOT', cfg.get('warp_root', ''))
    cfg['warp_root'] = str(resolve(warp)) if warp else ''
    return cfg


def model_config():
    cfg = read_yaml('configs/efficient_wam.yaml')
    for key, expected in dict(num_steps=10, num_video_frames=8, video_height=384,
                              video_width=320, action_horizon=16, action_dim=14).items():
        if cfg.get(key) != expected:
            raise ValueError(f'This full-prediction adapter requires {key}={expected}')
    for key, env in [('window_size', 'WINDOW_SIZE'), ('epsilon_action', 'EPSILON_ACTION')]:
        if env in os.environ:
            cfg[key] = type(cfg[key])(os.environ[env])
    if not 1 <= cfg['window_size'] <= 10:
        raise ValueError('window_size must be in [1, 10]')
    if not math.isfinite(cfg['epsilon_action']) or cfg['epsilon_action'] < 0:
        raise ValueError('epsilon_action must be finite and nonnegative')
    if cfg['max_rounds'] < 10 or cfg['warmup_queries'] < 0:
        raise ValueError('Invalid round limit or warmup count')
    return cfg


def model_args(p):
    return SimpleNamespace(repo=Path(p['efficient_wam_root']), checkpoint=Path(p['checkpoint']),
                           action_stats=Path(p['action_stats']), wan_root=Path(p['wan_root']))


def task_names(filename):
    names = [s.strip() for s in resolve(filename).read_text().splitlines()
             if s.strip() and not s.lstrip().startswith('#')]
    if not names or len(names) != len(set(names)):
        raise ValueError('Task list must contain unique task names')
    if any(not n.replace('_', '').isalnum() for n in names):
        raise ValueError('Invalid task name')
    return names


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def model_identity(p):
    """Content identities used to reject stale calibration files."""
    source_root = Path(p['efficient_wam_root'])/'inference/robotwin/EfficientWAM'
    sources = {str(f.relative_to(source_root)): sha256(f)
               for f in sorted(source_root.rglob('*.py'))}
    return dict(checkpoint=sha256(p['checkpoint']), action_stats=sha256(p['action_stats']),
                wan_config=sha256(Path(p['wan_root'])/'config.json'),
                model_sources=sources,
                num_steps=10, shift=5.0, video_shape=[8, 384, 320], action_shape=[16, 14],
                norms=['future_video_RMS', 'normalized_action_Linf'])
