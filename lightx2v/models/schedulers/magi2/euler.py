# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 uses independent noise streams and separate audio/video Euler schedules."""

import hashlib
import math

import torch

from lightx2v.models.networks.magi2.layers import sinusoidal_embedding_1d


def latent_lengths(seconds):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive")
    frames = seconds * 25
    if abs(frames - round(frames)) <= 1e-6:
        frames = round(frames)
    n = max(1, math.ceil((frames - 2) / 4) + 1)
    # The container includes a copy of the final frame.
    return n, math.ceil((4 * n - 2) / 25 * 44100 / 1024)


def _noise(shape, seed, stream, device):
    key = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(key[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=gen, dtype=torch.float32).to(device)


class Magi2EulerScheduler:
    def __init__(self, seq, seed, steps, first_frame):
        device = seq.x.device
        self.video = _noise((48, *seq.grid), seed, "base_video", device)
        self.audio = _noise((seq.av_len - seq.video_len, 64), seed, "base_audio", device)
        self.start = int(first_frame is not None)
        if first_frame is not None:
            self.video[:, :1].copy_(first_frame)

        t = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
        tv, ta = 7 * t / (1 + 6 * t), 3 * t / (1 + 2 * t)
        self.dv, self.da = (tv[:-1] - tv[1:]).to(device), (ta[:-1] - ta[1:]).to(device)
        self.embed = sinusoidal_embedding_1d(64, torch.stack((tv, ta)).flatten().to(device) * 1000).view(2, steps + 1, 64)
        self.features = torch.zeros_like(seq.x)
        self.begin = self.start * math.prod(seq.grid[1:])
        self.features[: self.begin] = self.embed[0, -1]
        self.features[seq.av_len : seq.valid] = self.embed[0, -1]

    def time_features(self, seq, i):
        self.features[self.begin : seq.video_len] = self.embed[0, i]
        self.features[seq.video_len : seq.av_len] = self.embed[1, i]
        return self.features

    def step(self, model, seq, i):
        prediction = seq.predict(model, self.video, self.audio, self.time_features(seq, i))
        self.update(i, *prediction)

    def update(self, i, v, a):
        self.video[:, self.start :].sub_(v[:, self.start :] * self.dv[i])
        self.audio.sub_(a * self.da[i])
