"""Held-out finite-difference probes; empirical coefficients, not certified bounds."""
import torch
from .numerics import sequential, Serial


@torch.inference_mode()
def measure(velocity, condition, deltas, seed, magnitude=.05):
    layout, initial = condition['layout'], condition['initial']
    ev = Serial(velocity)
    path = sequential(initial, deltas, ev.evaluate)['states']
    anchor = ev.evaluate([0], initial[None])[0]
    extrapolated = [initial]
    for dt in deltas:
        extrapolated.append(extrapolated[-1] + anchor * dt)
    ell = torch.zeros((len(deltas), 2, 2), device=initial.device, dtype=torch.float64)
    gen = torch.Generator(device=initial.device).manual_seed(seed)
    records = []
    offsets = [0, layout.video_size, layout.size]
    for i in range(len(deltas)):
        print(f'  sensitivity step {i+1}/{len(deltas)}', flush=True)
        base = path[i]
        value = ev.evaluate([i], base[None])[0]
        for block in range(2):
            for kind in ('anchor_extrapolation', 'random'):
                direction = torch.zeros_like(base)
                lo, hi = offsets[block:block+2]
                direction[lo:hi] = (extrapolated[i] - base)[lo:hi]
                direction *= condition['free']
                size = layout.norms(direction)[block]
                if kind == 'random' or size < 1e-10:
                    direction[lo:hi] = torch.randn(hi-lo, generator=gen, device=initial.device)
                    direction *= condition['free']
                    direction *= (magnitude / layout.norms(direction)[block]).float()
                actual = layout.norms((base + direction) - base)[block]
                if not torch.isfinite(actual) or actual <= 0:
                    raise ValueError('Invalid/rounded-away sensitivity probe')
                y = ev.evaluate([i], (base + direction)[None])[0]
                ratio = layout.norms(y-value) / actual
                if not torch.isfinite(ratio).all():
                    raise FloatingPointError('Nonfinite sensitivity')
                ell[i, :, block] = torch.maximum(ell[i, :, block], ratio)
                records.append(dict(step=i, input_block=block, direction=kind,
                                    input_norm=float(actual), ratios=ratio.cpu().tolist()))
    return ell, dict(nfe=ev.nfe, probes=records)
