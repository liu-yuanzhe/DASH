"""Anchor extrapolation, retained-window Picard and cumulative action budget.

Video RMS and normalized-action infinity norms; empirical 2x2 sensitivities.
First position uses exactly the sequential FP32 Euler operation. Its discrepancy
relative to that discrete update is zero. Other prefix rounding is accounted for.
"""
import math
import torch


def weights(sensitivity, deltas):
    ell = sensitivity.double()
    if ell.shape != (len(deltas), 2, 2) or not torch.isfinite(ell).all() or (ell < 0).any():
        raise ValueError('Expected finite nonnegative sensitivity[T,2,2]')
    k = ell * deltas.to(ell.device).double().abs()[:, None, None]
    row = ell.new_tensor([0., 1.])
    terminal = torch.empty((len(deltas), 2), device=ell.device, dtype=torch.float64)
    for i in reversed(range(len(deltas))):
        terminal[i] = row
        row = row @ (torch.eye(2, device=ell.device, dtype=torch.float64) + k[i])
    if not torch.isfinite(terminal).all():
        raise ValueError('Sensitivity propagation overflow')
    return k, terminal


def sample(initial, deltas, layout, evaluate, sensitivity, *, window=5, epsilon=1., max_rounds=100):
    steps = len(deltas)
    if not 1 <= window <= steps or not math.isfinite(epsilon) or epsilon < 0 or max_rounds < 1:
        raise ValueError('Invalid window/budget/round limit')
    k, terminal = weights(sensitivity.to(initial.device), deltas)
    states = initial[None].repeat(steps + 1, 1)
    begin = initialized = anchors = 0
    cached = None
    spent = initial.new_zeros((), dtype=torch.float64)
    strides, trace = [], []
    for _ in range(max_rounds):
        if begin == steps:
            return dict(states=states, strides=strides, trace=trace,
                        indicator=float(spent), anchor_nfe=anchors)
        width = min(window, steps - begin)
        if initialized < begin + width:
            if cached is None:
                cached = evaluate([begin], states[begin:begin+1])[0]
                anchors += 1
            for i in range(initialized, begin + width):
                states[i+1] = states[i] + cached * deltas[i]
            initialized = begin + width
        old = states[begin:begin+width].clone()
        if cached is None:
            velocities = evaluate(list(range(begin, begin+width)), old)
            cached = velocities[0].clone()
        elif width == 1:
            velocities = cached[None]
        else:
            velocities = torch.cat((cached[None], evaluate(list(range(begin+1, begin+width)), old[1:])))
        dt = deltas[begin:begin+width].to(initial.device)
        inc = velocities * dt[:, None]
        new = states[begin] + inc.cumsum(0)
        new[0] = states[begin] + velocities[0] * deltas[begin]
        predecessors = torch.cat((states[begin:begin+1], new[:-1]))
        change = layout.norms(predecessors.double() - old.double())
        # Compare with the same discrete FP32 Euler operation used by baseline.
        rounding = layout.norms(new.double() - (predecessors + inc).double())
        residual = torch.einsum('nij,nj->ni', k[begin:begin+width], change) + rounding
        scores = (terminal[begin:begin+width] * residual).sum(-1)
        costs = spent + scores.cumsum(0)
        limits = epsilon * torch.arange(begin+1, begin+width+1, device=initial.device, dtype=torch.float64) / steps
        if not torch.isfinite(new).all() or not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite state/contribution')
        records = torch.stack((scores, costs, limits), -1).cpu().tolist()
        stride = next((i for i, (_, cost, limit) in enumerate(records) if cost > limit), width)
        states[begin+1:begin+width+1] = new
        trace.append(dict(anchor=begin, width=width, stride=stride,
                          scores=[r[0] for r in records], cumulative=[r[1] for r in records],
                          limits=[r[2] for r in records]))
        strides.append(stride)
        if stride:
            spent = costs[stride-1]
            begin += stride
            cached = None
    if begin == steps:
        return dict(states=states, strides=strides, trace=trace, indicator=float(spent), anchor_nfe=anchors)
    raise RuntimeError(f'DASH exhausted {max_rounds} rounds at {begin}/{steps}; no forced acceptance')
