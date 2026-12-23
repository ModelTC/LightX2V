"""Regression tests for the Responses reward hook and the original rubric."""

import json
import os
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image

from lightx2v_rl.rewards import responses_api
from lightx2v_rl.rewards._vendor.unifiedreward.prompts import T2I_PROMPT
from lightx2v_rl.rewards.async_http import RewardHTTPError
from lightx2v_rl.rewards.client import RemoteRewardError
from lightx2v_rl.rewards.image_client import compute_score

API_ENV = {
    "TOKENHUB_BASE_URL": "https://api.example.invalid/v1",
    "TOKENHUB_MODEL": "test-vision-model",
    "TOKENHUB_API_KEY": "test-key",
    "TOKENHUB_PROXY": "",
}

COMPLETION = {
    "status": "completed",
    "output": [
        {"type": "reasoning", "summary": []},
        {
            "type": "message",
            "content": [
                {
                    "type": "output_text",
                    "text": "**Alignment Score (1-5):** 3\nCoherence Score (1-5): 4\nStyle Score (1-5): 5",
                }
            ],
        },
    ],
}


class ResponsesRewardTest(unittest.IsolatedAsyncioTestCase):
    async def test_t2i_hook_keeps_the_old_rubric_and_metric_contract(self):
        with (
            patch.dict(os.environ, API_ENV),
            patch.object(responses_api, "post_json", new=AsyncMock(return_value=COMPLETION)) as post,
        ):
            scores = await compute_score(
                "test/t2i",
                Image.new("RGB", (8, 8)),
                "Three blue birds",
                {"task_type": "t2i"},
                unifiedreward_backend="responses",
                hps_weight=0,
                unifiedreward_weight=0.5,
            )
        _, endpoint, route = post.call_args.args
        self.assertEqual(endpoint, API_ENV["TOKENHUB_BASE_URL"])
        self.assertEqual(route, "/responses")
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer test-key"})
        self.assertFalse(kwargs["include_error_details"])
        payload = json.loads(kwargs["payload"])
        image, text = payload["input"][0]["content"]
        self.assertTrue(image["image_url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(text["text"], T2I_PROMPT.replace("{prompt}", "Three blue birds"))
        self.assertEqual(payload["model"], API_ENV["TOKENHUB_MODEL"])
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(scores["unifiedreward_normalized"], 0.75)
        self.assertEqual(scores["unifiedreward_alignment_raw"], 3)
        self.assertEqual(scores["score"], 0.375)

    async def test_explicit_route_overrides_environment(self):
        with (
            patch.dict(os.environ, API_ENV),
            patch.object(responses_api, "post_json", new=AsyncMock(return_value=COMPLETION)) as post,
        ):
            await compute_score(
                "test/t2i",
                Image.new("RGB", (8, 8)),
                "A bird",
                {"task_type": "t2i"},
                unifiedreward_backend="responses",
                unifiedreward_api_base_url="https://override.example.invalid/v1",
                unifiedreward_api_model="override-model",
                hps_weight=0,
            )
        self.assertEqual(post.call_args.args[1], "https://override.example.invalid/v1")
        self.assertEqual(json.loads(post.call_args.kwargs["payload"])["model"], "override-model")

    async def test_missing_route_fails_before_sending(self):
        for missing in ("TOKENHUB_BASE_URL", "TOKENHUB_MODEL"):
            with (
                self.subTest(missing=missing),
                patch.dict(os.environ, API_ENV),
                patch.object(responses_api, "post_json", new=AsyncMock()) as post,
            ):
                del os.environ[missing]
                with self.assertRaisesRegex(ValueError, missing):
                    await responses_api.score_image_async("A bird", Image.new("RGB", (8, 8)))
                post.assert_not_awaited()

    async def test_retries_rate_limits_and_stops_on_auth_failures(self):
        image = Image.new("RGB", (8, 8))
        with patch.dict(os.environ, API_ENV):
            rate_limit = RewardHTTPError(API_ENV["TOKENHUB_BASE_URL"], 429, "0")
            with patch.object(responses_api, "post_json", new=AsyncMock(side_effect=[rate_limit, COMPLETION])) as post:
                result = await responses_api.score_image_async("A bird", image, max_retries=1)
                self.assertEqual(result["normalized"], 0.75)
                self.assertEqual(post.await_count, 2)

            unauthorized = RewardHTTPError(API_ENV["TOKENHUB_BASE_URL"], 401, None)
            with patch.object(responses_api, "post_json", new=AsyncMock(side_effect=unauthorized)) as post:
                with self.assertRaisesRegex(RemoteRewardError, "HTTP 401"):
                    await responses_api.score_image_async("A bird", image, max_retries=2)
                post.assert_awaited_once()

    async def test_local_remains_the_default_and_responses_rejects_i2i(self):
        image = Image.new("RGB", (8, 8))
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("lightx2v_rl.rewards.unifiedreward.score_image_async", new=AsyncMock(return_value={"normalized": 0.5})) as local,
        ):
            result = await compute_score("test/t2i", image, "A bird", {"task_type": "t2i"}, hps_weight=0)
            self.assertEqual(result["score"], 0.5)
            local.assert_awaited_once()
        with self.assertRaisesRegex(ValueError, "supports T2I"):
            await compute_score(
                "test/i2i",
                image,
                "Make this blue",
                {"task_type": "i2i", "source_images": [image]},
                hps_weight=0,
                unifiedreward_backend="responses",
            )

    def test_incomplete_output_and_insecure_url_are_rejected(self):
        with self.assertRaisesRegex(RemoteRewardError, "did not complete"):
            responses_api.parse_completion({**COMPLETION, "status": "incomplete"})
        with self.assertRaisesRegex(ValueError, "must use HTTPS"):
            responses_api.validate_options("http://example.com/v1", "example", 0)
