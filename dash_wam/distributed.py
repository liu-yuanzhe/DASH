"""Persistent position workers. All inference communication is timed by callers."""
import torch
import torch.distributed as dist
from .numerics import Layout
from .models.efficient_wam import Velocity


class Pool:
    def __init__(self, model, timesteps, device, velocity_factory=Velocity):
        self.model, self.timesteps, self.device = model, timesteps, device
        self.factory = velocity_factory
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.nfe = self.batches = 0
        self.per_rank = [0] * self.world

    def command(self, value=None):
        obj = [value]
        dist.broadcast_object_list(obj, src=0, device=self.device)
        return obj[0]

    def condition(self, c=None, meta=None):
        if self.rank == 0:
            meta = dict(video_shape=c['layout'].video_shape, action_shape=c['layout'].action_shape,
                        context_shape=tuple(c['context'].shape), state_shape=tuple(c['state'].shape))
            self.command(('condition', meta))
        layout = Layout(tuple(meta['video_shape']), tuple(meta['action_shape']))
        values = []
        for key, dtype in [('context', torch.bfloat16), ('state', torch.float32)]:
            t = c[key].contiguous() if self.rank == 0 else torch.empty(meta[key+'_shape'], device=self.device, dtype=dtype)
            if t.dtype != dtype:
                raise TypeError(f'Unexpected {key} dtype')
            dist.broadcast(t, src=0)
            values.append(t)
        cond = dict(layout=layout, context=values[0], state=values[1], free=layout.mask(self.device))
        self.velocity = self.factory(self.model, cond, self.timesteps)
        self.model.configure_teacache(enabled=False, num_steps=10)
        self.nfe = self.batches = 0
        self.per_rank = [0] * self.world
        dist.barrier()

    def wave(self, indices, states=None):
        size = self.velocity.condition['layout'].size
        packed = torch.zeros((self.world, size), device=self.device, dtype=torch.float32)
        if self.rank == 0:
            packed[:len(indices)].copy_(states)
        dist.broadcast(packed, src=0)
        value = self.velocity(indices[self.rank], packed[self.rank]) if self.rank < len(indices) else torch.zeros(size, device=self.device)
        result = torch.empty(self.world * size, device=self.device)
        dist.all_gather_into_tensor(result, value.contiguous())
        return result.reshape(self.world, size)[:len(indices)]

    def evaluate(self, indices, states):
        if len(indices) != len(states) or not indices:
            raise ValueError('Invalid position evaluation request')
        self.nfe += len(indices)
        # Anchor/singletons are local; workers remain in the command loop.
        if len(indices) == 1:
            self.batches += 1
            self.per_rank[0] += 1
            return self.velocity(indices[0], states[0])[None]
        outputs = []
        for start in range(0, len(indices), self.world):
            ids = indices[start:start+self.world]
            self.command(('evaluate', ids))
            outputs.append(self.wave(ids, states[start:start+self.world]))
            self.batches += 1
            for i in range(len(ids)):
                self.per_rank[i] += 1
        return torch.cat(outputs)

    def serve(self):
        while True:
            kind, value = self.command()
            if kind == 'stop':
                return
            if kind == 'condition':
                self.condition(meta=value)
            elif kind == 'evaluate':
                self.wave(value)
            else:
                raise ValueError(kind)
