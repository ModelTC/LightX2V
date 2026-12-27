# SPDX-License-Identifier: Apache-2.0
"""A single MAGI-2 sequence. Reference audio precedes the visual rows even when it belongs to a video."""

import math

import torch

from .layers import ForwardContext, Magi2FourierRope
from .packing import MAGI2_MODALITY_AUDIO as AUDIO
from .packing import MAGI2_MODALITY_TEXT as TEXT
from .packing import MAGI2_MODALITY_VIDEO as VIDEO
from .packing import build_sp_shard_plan, grid_coords

AUDIO_FPS = 43.066
VIDEO_FPS = 25.0
REF_FPS = 12.5
TIME_SCALE = 5.0


def _video_times(count, fps, seconds, device):
    # Frame zero has its own latent. Later latents sit at the centres of the remaining intervals.
    times = torch.zeros(count, device=device)
    if count > 1:
        step = (seconds - 1 / fps) / (count - 1)
        times[1:] = 1 / fps + step * (torch.arange(count - 1, device=device, dtype=torch.float32) + 0.5)
    return times * TIME_SCALE


def _audio_times(count, step, device):
    return (torch.arange(count, device=device, dtype=torch.float32) + 0.5) * step * TIME_SCALE


def _reference_slots(cond, group, start):
    audios, videos = cond["ref_audios"], cond["ref_videos"]
    parents = cond["audio_parents"]
    paired = {p: len(audios[i]) / AUDIO_FPS for i, p in enumerate(parents) if p >= 0}
    slots = {}
    for i, parent in enumerate(parents):
        if parent < 0:
            slots[AUDIO, i] = group, start
            group += 1
            start += (len(audios[i]) / AUDIO_FPS + 1) * TIME_SCALE
    for i in range(len(cond["ref_images"])):
        slots["image", i] = group, start
        group += 1
        start += TIME_SCALE
    for i, video in enumerate(videos):
        slots[VIDEO, i] = group, start
        span = (4 * video.shape[1] - 3) / REF_FPS
        group += 1
        start += (max(span, paired.get(i, 0)) + 1) * TIME_SCALE
    return slots


class Magi2Sequence:
    def __init__(self, grid, audio_len, cond, model):
        device = model.device
        text = cond["text"]
        video_len = math.prod(grid)
        self.av_len = video_len + audio_len
        self.video_len = video_len
        self.grid = grid
        coords, modes, refs = [], [], []

        def add(kind, shape, group, times=None, *, pad=False):
            n = math.prod(shape)
            pos = grid_coords(shape=shape, ref_shape=(1, 1, 1) if kind == TEXT and not pad else shape, device=device)
            if kind == TEXT:
                pos[:, :3] = 0
                axis = torch.zeros(n, device=device) if pad else torch.arange(group, group + n, device=device)
            else:
                pos[:, 0].view(shape).copy_(times[:, None, None])
                axis = torch.full((n,), group, device=device)
            coords.append(torch.cat((axis[:, None], pos), dim=1))
            modes.append(torch.full((n,), kind, device=device, dtype=torch.long))

        frames = grid[0]
        seconds = max((4 * frames - 3) / VIDEO_FPS, audio_len / AUDIO_FPS)
        add(VIDEO, grid, 0, _video_times(frames, VIDEO_FPS, seconds, device))
        add(AUDIO, (audio_len, 1, 1), 1, _audio_times(audio_len, seconds / audio_len, device))
        add(TEXT, (len(text), 1, 1), 2)
        slots = _reference_slots(cond, len(text) + 3, (seconds + 1) * TIME_SCALE)

        for i, (audio, parent) in enumerate(zip(cond["ref_audios"], cond["audio_parents"], strict=True)):
            group, start = slots[VIDEO, parent] if parent >= 0 else slots[AUDIO, i]
            add(AUDIO, (len(audio), 1, 1), group, start + _audio_times(len(audio), 1 / AUDIO_FPS, device))
            refs.append(audio)
        for kind, values in (("image", cond["ref_images"]), (VIDEO, cond["ref_videos"])):
            for i, latent in enumerate(values):
                group, start = slots[kind, i]
                t, h, w = latent.shape[1:]
                times = _video_times(t, REF_FPS, (4 * t - 3) / REF_FPS, device)
                add(VIDEO, (t, h, w), group, start + times)
                refs.append(latent.flatten(1).T)

        self.valid = sum(len(m) for m in modes)
        self.plan = build_sp_shard_plan(self.valid, model.sp_group)
        pad = self.plan.num_pad
        if pad:
            add(TEXT, (pad, 1, 1), 0, pad=True)
        # The same rank owns these rows and positions for every Euler step.
        start = self.plan.sp_rank * self.plan.local_len
        self.rows = slice(start, start + self.plan.local_len)
        modality = torch.cat(modes)
        self.ctx = ForwardContext(modality[self.rows], self.valid)
        text_start = int((modality[:start] == TEXT).sum()) if start else 0
        words = torch.nn.functional.pad(text, (0, 0, 0, pad))
        self.local_text = words[text_start : text_start + self.ctx.sizes[TEXT]].to(device)
        rope = Magi2FourierRope(model.arch_config.rope_bands).to(device)
        self.rope = rope(torch.cat(coords)[self.rows])

        self.x = torch.zeros((self.valid + pad, 64), device=device, dtype=torch.float32)
        start = self.av_len + len(text)
        for rows in refs:
            self.x[start : start + len(rows), : rows.shape[1]].copy_(rows)
            start += len(rows)

    def set_latents(self, video, audio):
        self.x[: self.video_len, :48].copy_(video.flatten(1).T)
        self.x[self.video_len : self.av_len].copy_(audio)

    def split_prediction(self, out):
        return out[: self.video_len, :48].T.reshape(48, *self.grid), out[self.video_len : self.av_len]

    def predict(self, model, video, audio, time_features):
        self.set_latents(video, audio)
        return self.split_prediction(model(self, time_features))
