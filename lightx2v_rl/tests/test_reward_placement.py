"""Regression coverage for staged shared rewards and preserved score semantics."""

import socket
import unittest
from unittest.mock import AsyncMock, patch

import torch
from PIL import Image

from lightx2v_rl.rewards import image_client
from lightx2v_rl.rewards.common import decode_request, encode_request
from lightx2v_rl.rewards.native_process import read_frame, send_frame
from lightx2v_rl.rewards.server import ScoreEngine
from lightx2v_rl.training import image_common
from lightx2v_rl.training.config import load_training_recipe, validate_recipe
from lightx2v_rl.training.reward_placement import configure_verl_reward


class RewardPlacementTest(unittest.TestCase):
    def test_configures_native_pool_for_both_model_families(self):
        for recipe, profile, models in (
            ("wan_geo", "hpsv3_videoalign", "video"),
            ("qwen_image21_turbo_geo", None, "image"),
            ("qwen_image21_turbo_geo", "pickscore", "image"),
        ):
            with self.subTest(recipe=recipe, profile=profile):
                config = load_training_recipe(recipe, profile)
                validate_recipe(config)
                config.reward.placement = "colocate"
                config.reward.colocate_devices = [0, 1]
                configure_verl_reward(config)
                reward = config.reward
                self.assertIsNone(reward.custom_reward_function.path)
                self.assertTrue(reward.models.visual.offload)
                self.assertEqual(list(reward.models.visual.placement.devices), [0, 1])
                self.assertEqual(reward.models.visual.dispatch_batch_size, 1)
                self.assertEqual(reward.models.visual.executor.kwargs.task, models)
                self.assertTrue(reward.reward_functions.visual.required)
                self.assertTrue(config.algorithm.reward_advantage.weights)

    def test_shared_group_has_a_barrier_on_both_sides_of_scoring(self):
        events = []

        async def score(*args, **kwargs):
            events.append("score")
            return [1.0]

        with (
            patch.object(image_common.dist, "is_initialized", return_value=True),
            patch.object(image_common.dist, "barrier", side_effect=lambda: events.append("barrier")),
            patch.object(image_common, "score_group", new=AsyncMock(side_effect=score)),
        ):
            self.assertEqual(image_common.score_training_group([], "prompt", {"placement": "colocate"}), [1.0])
        self.assertEqual(events, ["barrier", "score", "barrier"])

    def test_private_transport_has_frame_boundaries(self):
        sender, receiver = socket.socketpair()
        with sender, receiver:
            send_frame(sender, b"x")
            send_frame(sender, b"next")
            self.assertEqual(read_frame(receiver), b"x")
            self.assertEqual(read_frame(receiver), b"next")
            sender.close()
            with self.assertRaises(EOFError):
                read_frame(receiver)

    def test_hps_recipes_route_images_and_videos(self):
        for profile, image_metric, video_metric in (
            ("hpsv3", "hpsv3_standard", "hpsv3_general"),
            ("hpsv2_1", "hpsv2_1", "hpsv2_1"),
            ("hpsv3_plus_plus", "hpsv3_plus_plus", "hpsv3_plus_plus"),
        ):
            with self.subTest(profile=profile):
                image = load_training_recipe("qwen_image21_turbo_geo", profile)
                self.assertEqual(image.reward.custom_reward_function.reward_kwargs.hps_metric, image_metric)
                video = load_training_recipe("wan_geo", profile)
                self.assertEqual(dict(video.reward.custom_reward_function.reward_kwargs.weights), {video_metric: 1.0})
                self.assertEqual(video.algorithm.reward_advantage.weights[video_metric + "_raw"], 1.0)
                sdxl = load_training_recipe("sdxl_diffusionart", profile)
                self.assertEqual(sdxl.reward.hps_metric, image_metric)
                self.assertEqual(sdxl.reward.pickscore_scale, 1.0)

    def test_hpsv3_plus_plus_iteration_reaches_model(self):
        video = torch.zeros((1, 3, 4, 4), dtype=torch.uint8)
        metric = "hpsv3_plus_plus"

        class Scorer:
            def score(self, video, prompt, *, iter_step):
                return iter_step

        engine = ScoreEngine(hpsv3_plus_plus=Scorer())
        payload = encode_request(video, "prompt", [metric], 16, hps_iteration=0.42)
        self.assertEqual(engine.score(*decode_request(payload)), {metric: 0.42})


class NativeImageTest(unittest.IsolatedAsyncioTestCase):
    async def test_preserves_calibration_and_i2i_reference(self):
        source = Image.new("RGB", (8, 8))
        image = Image.new("RGBA", (8, 8))

        def judge(task, prompt, output, refs, *, max_tokens):
            self.assertEqual(task, "i2i")
            self.assertEqual(output.mode, "RGB")
            self.assertEqual(len(refs), 1)
            return {"normalized": 0.8}

        def visual(video, prompt, extra_info, *, weights, aggregation):
            self.assertEqual(video.shape, (1, 3, 8, 8))
            self.assertEqual(weights, {"hpsv3_standard": 1.0, "pickscore": 0.1})
            return {"hpsv3_standard_raw": 3.0, "pickscore_raw": 20.0, "pickscore": 2.0}

        with patch.object(image_client.aiohttp, "ClientSession") as http:
            result = await image_client.compute_score(
                "test",
                image,
                "edit",
                {"task_type": "i2i", "source_images": [source]},
                hps_weight=0.5,
                pickscore_weight=0.1,
                hps_offset=1.0,
                hps_scale=2.0,
                local_visual=visual,
                local_unifiedreward=judge,
            )
        http.assert_not_called()
        self.assertAlmostEqual(result["score"], 3.3)
        self.assertEqual(result["hpsv3_standard_calibrated"], 1.0)
        self.assertEqual(result["hps_calibrated"], 1.0)
        self.assertEqual(result["unifiedreward_normalized"], 0.8)
        self.assertEqual(result["pickscore_raw"], 20.0)
