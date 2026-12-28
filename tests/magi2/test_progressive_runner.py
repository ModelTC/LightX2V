# SPDX-License-Identifier: Apache-2.0
"""Exercise both MAGI-2 request paths without model weights or GPUs."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

with patch.dict(os.environ, SKIP_PLATFORM_CHECK="1"):
    from lightx2v.models.runners.base_runner import BaseRunner
    from lightx2v.models.runners.magi2.magi2_runner import Magi2Runner
    from lightx2v.utils.profiler import no_sync_profiling


class ProgressiveRunnerTest(unittest.TestCase):
    def setUp(self):
        runner = Magi2Runner.__new__(Magi2Runner)
        BaseRunner.__init__(runner, {"model_cls": "magi2", "task": "t2av"})
        self.runner = runner
        self.request = {"task": "t2av", "prompt": "A wave on a beach."}

    def test_opt_in_and_warmup(self):
        runner = self.runner
        self.assertFalse(runner.prepare_request(self.request).progressive_resolution)
        runner.config["request_defaults"] = {"progressive_resolution": True}
        self.assertTrue(runner.prepare_request(self.request).progressive_resolution)
        for override in ({"resolution": "540p"}, {"fps": 12.5}, {"infer_steps": 4}, {"size": [512, 896]}):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "progressive_resolution"):
                runner.prepare_request(self.request | override)
        for i, expected in enumerate((("540p", 12.5), ("720p", 25))):
            info = runner._prepare_warmup_inputs(i, "t2av")
            self.assertFalse(info.progressive_resolution)
            self.assertEqual((info.resolution, info.fps), expected)

    def test_progressive_then_baseline(self):
        runner = self.runner
        runner.device = torch.device("cpu")
        runner.world_size = 1
        runner.is_main_process = True
        runner._stages = runner.sp_group = runner.model = None
        runner.arch_config = SimpleNamespace(vae_stride=(4, 16, 16), video_in_channels=1, audio_in_channels=1, time_channel_dim=64)
        runner.init_scheduler()
        runner.model = Mock()
        runner.text_encoder = Mock()
        runner.text_encoder.encode.return_value = torch.ones(1, 4)
        runner.video_vae, runner.turbo_vae, runner.audio_vae = Mock(), Mock(), Mock()
        runner.video_vae.encode_refinement.return_value = torch.zeros(1, 32, 45, 80)
        runner.turbo_vae.decode_to_uint8.side_effect = [torch.zeros(125, 1, 1, 3, dtype=torch.uint8) for _ in range(3)]
        calls = []

        def infer(*, seq, video_tokens, audio_tokens, **kwargs):
            calls.append((seq.grid, seq.A))
            return torch.zeros_like(video_tokens), torch.zeros_like(audio_tokens)

        runner.model.infer.side_effect = infer
        runner._denoise = Mock(wraps=runner._denoise)
        request = self.request | {"seconds": 5, "generate_audio": True}
        with no_sync_profiling(), patch.object(runner.scheduler, "prepare_step", wraps=runner.scheduler.prepare_step) as prepare:
            video, _, fps = runner._run_generation(runner.prepare_request(request | {"progressive_resolution": True}))
            self.assertEqual((len(video), fps), (126, 25))
            self.assertEqual([call.kwargs["fps"] for call in runner._denoise.call_args_list], [25, 25])
            self.assertEqual(calls, [((32, 32, 56), 218)] * 16 + [((32, 45, 80), 218)] * 4)
            self.assertEqual([call.args[0] for call in prepare.call_args_list], list(range(16)) + [12, 13, 14, 15])
            encode = runner.video_vae.encode_refinement
            self.assertEqual(len(encode.call_args.args[0]), 125)
            self.assertEqual(encode.call_args.kwargs, dict(width=1280, height=720))
            runner.text_encoder.encode.assert_called_once()
            runner.audio_vae.decode.assert_called_once()
            calls.clear()
            runner._run_generation(runner.prepare_request(request))
            self.assertEqual(calls, [((32, 45, 80), 218)] * 16)
            encode.assert_called_once()

    def test_direct_decoder_repeats_only_the_final_frame(self):
        runner = self.runner
        runner.config["magi2_direct_video_output"] = True
        runner.is_main_process = True
        runner.turbo_vae = Mock()
        grid = torch.zeros(1, 1, 2, 1, 1)
        runner._decode_video(grid, "turbo")
        runner._decode_video(grid, "turbo", repeat_last_frame=True)
        calls = runner.turbo_vae.decode_to_uint8.call_args_list
        self.assertEqual([call.kwargs["repeat_last_frame"] for call in calls], [False, True])
