"""Exercise the production reward client and handlers without opening a port or loading a checkpoint."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import torch
from PIL import Image

from lightx2v_rl.rewards.client import RemoteRewardError
from lightx2v_rl.rewards.unifiedreward import _parse_completion, build_request
from lightx2v_rl.rewards.unifiedreward_model import UnifiedRewardModel
from lightx2v_rl.rewards.unifiedreward_server import _check_snapshot, create_app, parse_args


class Inputs(dict):
    @property
    def input_ids(self):
        return self["input_ids"]

    def to(self, device):
        return self


class UnifiedRewardHttpTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.judge = UnifiedRewardModel.__new__(UnifiedRewardModel)
        self.judge.processor = Mock()
        self.judge.processor.apply_chat_template.return_value = Inputs(input_ids=torch.tensor([[11, 12, 13]]))
        self.judge.model = Mock()
        self.judge.model.generation_config.eos_token_id = [2, 3]
        self.judge.model.generate.return_value = torch.tensor([[11, 12, 13, 42, 2]])
        self.picture = Image.new("RGB", (16, 16), "red")
        self.app = create_app(self.judge, device="cpu", max_model_len=7)

    def route(self, method, path):
        return next(r.handler for r in self.app.router.routes() if r.method == method and r.resource.canonical == path)

    async def post(self, payload):
        request = SimpleNamespace(content_type="application/json", json=AsyncMock(return_value=payload))
        return await self.route("POST", "/v1/chat/completions")(request)

    async def test_health(self):
        response = await self.route("GET", "/health")(None)
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.text)["model"], "UnifiedReward")

    async def test_edit_order_prompt_and_generation(self):
        reference = Image.new("RGB", (16, 16), "blue")
        request = build_request("i2i", "change blue to red", self.picture, [reference], max_tokens=4)
        self.judge.processor.tokenizer.decode.return_value = '{"score": [20,10]}'
        response = await self.post(request)
        self.assertEqual(response.status, 200)
        result = json.loads(response.text)
        self.assertEqual(result["usage"], {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
        self.assertAlmostEqual(_parse_completion(result, "i2i")["normalized"], 0.6)
        args, kwargs = self.judge.processor.apply_chat_template.call_args
        parts = args[0][0]["content"]
        self.assertGreater(parts[0]["image"].getpixel((0, 0))[2], 240)
        self.assertGreater(parts[1]["image"].getpixel((0, 0))[0], 240)
        self.assertEqual(parts[2], request["messages"][0]["content"][2])
        self.assertFalse(kwargs["enable_thinking"])
        self.assertTrue(kwargs["add_generation_prompt"])
        self.assertFalse(self.judge.model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(self.judge.model.generate.call_args.kwargs["max_new_tokens"], 4)
        self.judge.processor.tokenizer.decode.assert_called_once_with([42, 2], skip_special_tokens=True)

    async def test_text_to_image_matches_colocated(self):
        request = build_request("t2i", "red", self.picture, max_tokens=2)
        self.judge.processor.tokenizer.decode.return_value = "Alignment Score (1-5): 3\nCoherence Score (1-5): 4\nStyle Score (1-5): 5"
        result = _parse_completion(json.loads((await self.post(request)).text), "t2i")
        self.assertEqual(result["normalized"], 0.75)
        self.assertEqual(result, self.judge.score(json.dumps(["t2i", request]), "cpu"))

    async def test_truncated_output_rejected_by_client(self):
        self.judge.model.generate.return_value = torch.tensor([[11, 12, 13, 42, 43]])
        self.judge.processor.tokenizer.decode.return_value = "truncated"
        result = json.loads((await self.post(build_request("t2i", "red", self.picture, max_tokens=2))).text)
        self.assertEqual(result["choices"][0]["finish_reason"], "length")
        with self.assertRaisesRegex(RemoteRewardError, "did not finish"):
            _parse_completion(result, "t2i")

    async def test_reject_invalid_options_and_context_overflow(self):
        request = build_request("t2i", "red", self.picture, max_tokens=4)
        for overrides in (
            {"model": "other"},
            {"temperature": 1},
            {"stream": True},
            {"n": 2},
            {"seed": 123},
            {"chat_template_kwargs": {"enable_thinking": True}},
            {"max_tokens": 5},
            {"max_tokens": False},
            {"messages": []},
        ):
            with self.subTest(overrides=overrides):
                response = await self.post({**request, **overrides})
                self.assertEqual(response.status, 400)
                self.assertIn("error", json.loads(response.text))
        self.judge.model.generate.assert_not_called()

    async def test_no_external_or_invalid_images(self):
        request = build_request("t2i", "red", self.picture, max_tokens=4)
        for url in ("https://example.invalid/a.jpg", "file:///a.jpg", "data:image/jpeg;base64,?", "data:image/jpeg;base64,AA=="):
            request["messages"][0]["content"][0]["image_url"]["url"] = url
            self.assertEqual((await self.post(request)).status, 400)
        self.judge.processor.apply_chat_template.assert_not_called()

    async def test_malformed_json(self):
        request = SimpleNamespace(content_type="application/json", json=AsyncMock(side_effect=ValueError))
        response = await self.route("POST", "/v1/chat/completions")(request)
        self.assertEqual(response.status, 400)


class UnifiedRewardLaunchTest(unittest.TestCase):
    def test_unsupported_tensor_parallelism(self):
        with self.assertRaises(SystemExit):
            parse_args(["--model", "unused", "--tensor-parallel-size", "2"])

    def test_snapshot_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing"):
                _check_snapshot(root)
            (root / "download-manifest.json").write_text(json.dumps({"complete": True, "files": [{"rfilename": "model", "size": 4}]}))
            (root / "model").write_bytes(b"123")
            with self.assertRaisesRegex(ValueError, "truncated"):
                _check_snapshot(root)
            (root / "model").write_bytes(b"1234")
            _check_snapshot(root)
