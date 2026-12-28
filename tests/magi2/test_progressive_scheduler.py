# SPDX-License-Identifier: Apache-2.0
"""CPU checks for MAGI-2 refinement on the tail of the full Euler schedule."""

import os
import unittest
from unittest.mock import patch

import torch

with patch.dict(os.environ, SKIP_PLATFORM_CHECK="1"):
    from lightx2v.models.schedulers.magi2.euler_scheduler import Magi2EulerScheduler, sample_noise


class ProgressiveSchedulerTest(unittest.TestCase):
    def setUp(self):
        self.scheduler = Magi2EulerScheduler({})
        self.video = torch.arange(24, dtype=torch.bfloat16).reshape(2, 3, 2, 2)
        self.audio = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        self.rng = dict(seed=42, device=torch.device("cpu"))
        self.options = dict(num_steps=16, video_shift=7.0, audio_shift=3.0, **self.rng)

    def test_refinement_uses_last_four_video_and_audio_steps(self):
        scheduler = self.scheduler
        scheduler.init_refinement(clean_video=self.video, clean_audio=self.audio, start_step=12, **self.options)
        self.assertEqual(scheduler.num_steps, 16)
        self.assertEqual(scheduler.video_grid, (3, 2, 2))

        video = self.video.float().flatten(1).T
        video_noise = sample_noise(self.video.shape, stream="refine_video", **self.rng).flatten(1).T
        audio_noise = sample_noise(self.audio.shape, stream="refine_audio", **self.rng)
        video_t, audio_t = scheduler.prepare_step(12)
        torch.testing.assert_close(video_t, torch.full((3,), 0.7))
        self.assertAlmostEqual(audio_t, 0.5)
        torch.testing.assert_close(scheduler.video_latents, 0.3 * video + 0.7 * video_noise)
        torch.testing.assert_close(scheduler.audio_latents, 0.5 * self.audio + 0.5 * audio_noise)

        # The exact flow velocity must recover both clean inputs after just the four remaining updates.
        for step in range(12, 16):
            scheduler.step(step, video_noise - video, audio_noise - self.audio)
        torch.testing.assert_close(scheduler.video_latents, video)
        torch.testing.assert_close(scheduler.audio_latents, self.audio)

    def test_silent_refinement_holds_first_frame_and_resets_request_state(self):
        scheduler = self.scheduler
        scheduler.init_request(num_steps=16, video_thw=(3, 2, 2), video_channels=2, audio_tokens=5, audio_dim=4, **self.rng)
        torch.testing.assert_close(scheduler.video_latents, sample_noise((1, *self.video.shape), stream="base_video", **self.rng)[0].flatten(1).T)
        torch.testing.assert_close(scheduler.audio_latents, sample_noise((1, *self.audio.shape), stream="base_audio", **self.rng)[0])

        frame = torch.full_like(self.video[:, :1], -1)
        scheduler.init_refinement(clean_video=self.video, clean_audio=None, first_frame_latent=frame, start_step=12, **self.options)
        self.assertIsNone(scheduler.audio_latents)
        video_t, _ = scheduler.prepare_step(12)
        torch.testing.assert_close(video_t, torch.tensor([0.0, 0.7, 0.7]))
        held = frame.float().flatten(1).T
        torch.testing.assert_close(scheduler.video_latents[:4], held)
        scheduler.step(12, torch.ones_like(scheduler.video_latents))
        torch.testing.assert_close(scheduler.video_latents[:4], held)

        scheduler.init_refinement(clean_video=self.video, clean_audio=None, start_step=8, num_steps=16, video_shift=1.0, audio_shift=1.0, **self.rng)
        video_t, _ = scheduler.prepare_step(8)
        torch.testing.assert_close(video_t, torch.full((3,), 0.5))

    def test_refinement_rejects_invalid_start(self):
        for start in (-1, 0, 16, 17):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "start_step"):
                self.scheduler.init_refinement(clean_video=self.video, clean_audio=None, start_step=start, **self.options)
