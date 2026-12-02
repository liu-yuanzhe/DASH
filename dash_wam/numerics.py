"""Native FP32 Euler states; fixed observed video bin; two modality norms."""
from dataclasses import dataclass
import math
import torch


@dataclass
class Layout:
    video_shape: tuple
    action_shape: tuple

    @property
    def video_size(self):
        return math.prod(self.video_shape)

    @property
    def size(self):
        return self.video_size + math.prod(self.action_shape)

    def pack(self, video, action):
        return torch.cat((video.reshape(-1), action.reshape(-1))).float()

    def unpack(self, state):
        return state[:self.video_size].reshape(self.video_shape), state[self.video_size:].reshape(self.action_shape)

    def mask(self, device):
        v = torch.ones(self.video_shape, dtype=torch.bool, device=device)
        v[:, :, :1] = False
        return torch.cat((v.flatten(), torch.ones(math.prod(self.action_shape), device=device, dtype=torch.bool)))

    def norms(self, value):
        # Accept [...,D]; observed frame is excluded from the video RMS.
        leading = value.shape[:-1]
        video = value[..., :self.video_size].reshape(*leading, *self.video_shape)
        video = video[..., 1:, :, :].reshape(*leading, -1).double()
        action = value[..., self.video_size:].double()
        return torch.stack((video.square().mean(-1).sqrt(), action.abs().amax(-1)), -1)


def sequential(initial, deltas, evaluate):
    states = [initial.clone()]
    for i, delta in enumerate(deltas):
        velocity = evaluate([i], states[-1][None])[0]
        states.append(states[-1] + velocity * delta)
    return dict(states=torch.stack(states), strides=[1] * len(deltas), trace=[], anchor_nfe=0)


class Serial:
    def __init__(self, velocity):
        self.velocity = velocity
        self.nfe = self.batches = 0

    def evaluate(self, indices, states):
        if len(indices) != len(states) or not indices:
            raise ValueError('Invalid evaluation request')
        self.nfe += len(indices)
        self.batches += len(indices)
        return torch.stack([self.velocity(i, x) for i, x in zip(indices, states)])
