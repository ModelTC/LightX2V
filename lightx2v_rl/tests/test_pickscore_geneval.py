"""PickScore transport and official GenEval dataset contract regressions."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf

from lightx2v_rl.evaluation.geneval import validate_images
from lightx2v_rl.rewards.image_client import compute_score
from lightx2v_rl.rewards.pickscore import PickScore
from lightx2v_rl.rewards.server import ScoreEngine
from lightx2v_rl.training.config import load_training_recipe, validate_recipe
from lightx2v_rl.training.image_common import validate_resume


class PickScoreTest(unittest.IsolatedAsyncioTestCase):
    async def test_rank_local_pickscore_does_not_open_a_reward_session(self):
        image = Image.new("RGB", (8, 10))
        with patch("lightx2v_rl.rewards.image_client.aiohttp.ClientSession") as session:
            result = await compute_score(
                "test",
                image,
                "A cat",
                {"task_type": "t2i"},
                unifiedreward_weight=0,
                hps_weight=0,
                pickscore_weight=0.5,
                local_pickscore=lambda img, prompt: 15.0,
            )
        session.assert_not_called()
        self.assertEqual(result["pickscore_raw"], 15.0)
        self.assertEqual(result["score"], 7.5)

    async def test_image_hook_handles_t2i_and_i2i_as_a_single_frame(self):
        with patch(
            "lightx2v_rl.rewards.image_client.video_client.compute_score_async",
            new=AsyncMock(return_value={"pickscore": 7.5, "pickscore_raw": 15.0, "score": 7.5}),
        ) as score:
            for task in ("t2i", "i2i"):
                sources = [] if task == "t2i" else ["/unused/source.png"]
                result = await compute_score(
                    "test",
                    Image.new("RGB", (8, 10)),
                    "A cat",
                    {"task_type": task, "source_images": sources},
                    unifiedreward_weight=0,
                    hps_weight=0,
                    pickscore_weight=0.5,
                )
                self.assertEqual(result, {"pickscore": 7.5, "pickscore_raw": 15.0, "score": 7.5, "task_is_i2i": float(task == "i2i")})
                self.assertEqual(score.call_args.args[1].shape, (1, 3, 10, 8))
                self.assertEqual(score.call_args.kwargs["weights"], {"pickscore": 0.5})

    def test_video_uses_evenly_spaced_frames_and_averages_raw_logits(self):
        class Batch(dict):
            def to(self, device):
                return self

        def processor(images=None, text=None, **kwargs):
            if images is None:
                self.assertEqual(text, ["A cat"])
                return Batch(features=torch.tensor([[1.0, 0.0]]))
            levels = [np.asarray(image)[0, 0, 0] for image in images]
            self.assertEqual(levels, [0, 2, 4])
            return Batch(features=torch.tensor([[float(level == 0), float(level != 0)] for level in levels]))

        scorer = PickScore("model", "processor", device="cpu", max_frames=3)
        scorer.processor = processor
        scorer.model = SimpleNamespace(
            get_image_features=lambda features: features,
            get_text_features=lambda features: features,
            logit_scale=torch.tensor(3.0).log(),
        )
        video = torch.arange(5, dtype=torch.uint8).view(5, 1, 1, 1).expand(-1, 3, 8, 8)
        engine = ScoreEngine(pickscore=scorer)
        self.assertEqual(engine.health()["metrics"], ["pickscore"])
        self.assertAlmostEqual(engine.score(video, "A cat", ["pickscore"], 16)["pickscore"], 1.0)

    def test_reward_advantages_are_configured_for_wan_and_qwen_image21(self):
        for name in ("wan_geo", "qwen_image21_turbo_geo"):
            recipe = load_training_recipe(name, "pickscore")
            validate_recipe(recipe)
            self.assertEqual(recipe.algorithm.reward_advantage.weights.pickscore_raw, 1.0)
        for name in ("qwen_image_2512_diffusionart", "z_image_turbo_geo"):
            config = load_training_recipe(name, "pickscore")
            self.assertEqual(config.reward.pickscore_weight, 1.0)
            self.assertEqual(config.reward.unifiedreward_weight, 0.0)
            self.assertEqual(config.reward.hps_weight, 0.0)


class GenEvalTest(unittest.TestCase):
    def test_resume_training_only_geneval_checkpoint_without_validation_manifest(self):
        config = load_training_recipe("qwen_image_2512_diffusionart")
        previous = OmegaConf.to_container(config, resolve=True)
        del previous["data"]["val_files"]
        state = {"config": previous, "dataset_fingerprint": "same-train", "world_size": 1, "rollout": 1}
        validate_resume(state, config, SimpleNamespace(fingerprint="same-train"), 1)
        with self.assertRaisesRegex(ValueError, "manifests changed"):
            validate_resume(state, config, SimpleNamespace(fingerprint="different-train"), 1)

    def test_image_recipes_use_geneval_with_single_and_multiple_rewards(self):
        for recipe, reward in (
            ("sdxl_diffusionart", "pickscore"),
            ("sdxl_diffusionart_flash", "diffusionart_multireward"),
            ("z_image_turbo_diffusionart_flash", None),
            ("z_image_turbo_longcat_geo", "diffusionart_multireward"),
            ("qwen_image_2512_diffusionart", None),
            ("qwen_image_2512_longcat_geo", "diffusionart_multireward"),
        ):
            with self.subTest(recipe=recipe, reward=reward):
                data = load_training_recipe(recipe, reward).data
                self.assertEqual(list(data.train_files), ["lightx2v_rl/data/diffusionart_geneval/train.jsonl"])
                self.assertEqual(list(data.val_files), ["lightx2v_rl/data/diffusionart_geneval/val.jsonl"])

    def test_partial_result_requires_opt_in_and_matching_metadata(self):
        prompts = [{"prompt": "a cat", "tag": "single_object"}, {"prompt": "a dog", "tag": "single_object"}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            group = root / "00000"
            samples = group / "samples"
            samples.mkdir(parents=True)
            metadata = group / "metadata.jsonl"
            metadata.write_text(json.dumps(prompts[0]), encoding="utf-8")
            Image.new("RGB", (8, 8)).save(samples / "0000.png")
            self.assertEqual(validate_images(root, prompts, 1, True), 1)
            with self.assertRaisesRegex(ValueError, "Expected 2 official prompt"):
                validate_images(root, prompts, 1, False)
            metadata.write_text(json.dumps(prompts[1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match official prompt"):
                validate_images(root, prompts, 1, True)
