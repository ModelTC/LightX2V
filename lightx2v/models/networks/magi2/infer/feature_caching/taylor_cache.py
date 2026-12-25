# SPDX-License-Identifier: Apache-2.0
"""First-order TaylorSeer-style extrapolation of MAGI-2 flow velocities."""

from collections import deque

import torch


class Magi2TaylorCache:
    """Keep only real predictions. Step numbers in deployment JSON start at one."""

    def __init__(self, skip_steps, steps: int):
        if not isinstance(skip_steps, list) or any(type(i) is not int or not 3 <= i < steps for i in skip_steps):
            raise ValueError("taylor_skip_steps must be a list of step numbers from 3 to infer_steps - 1")
        if any(b <= a for a, b in zip(skip_steps, skip_steps[1:])):
            raise ValueError("taylor_skip_steps must be strictly increasing")
        if any(c - a == 2 for a, c in zip(skip_steps, skip_steps[2:])):
            raise ValueError("taylor_skip_steps allows at most two consecutive predictions")
        self.skip = {i - 1 for i in skip_steps}
        self.history = deque(maxlen=2)

    def record(self, index, video, audio):
        if self.skip and index < max(self.skip):
            self.history.append((index, video, audio))

    def predict(self, index, video_ts, audio_ts):
        (i, v0, a0), (j, v1, a1) = self.history

        def extrapolate(x, y, ts):
            # Scheduler timesteps are CPU tensors. Each modality has its own shift.
            ratio = float((ts[index] - ts[j]) / (ts[j] - ts[i]))
            return torch.lerp(y, x, -ratio)

        video = extrapolate(v0, v1, video_ts)
        audio = None if a1 is None else extrapolate(a0, a1, audio_ts)
        if index == max(self.skip):
            self.history.clear()
        return video, audio
