# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for staged MiniMax-H3 conditioning without model weights."""

import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

HAS_RUNNER = sys.version_info >= (3, 10) and all(find_spec(name) is not None for name in ("lightx2v", "torch", "numpy", "PIL", "safetensors", "transformers", "imageio_ffmpeg", "loguru"))
if HAS_RUNNER:
    import numpy as np
    import torch
    from PIL import Image

    from lightx2v.models.networks.minimax_h3.packing_ref2av import MiniMaxH3PreparedReference
    from lightx2v.models.runners.minimax_h3.rocm_h3_cache import prepare_conditions, prepare_keyframes


@unittest.skipUnless(HAS_RUNNER, "requires LightX2V runner dependencies")
class TestH3Conditioning(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "audio_vae").mkdir()
        (root / "audio_vae/config.json").write_text('{"sampling_rate": 44100}', encoding="utf-8")
        self.cache = root / "cache"
        self.runner = Mock(config={"model_path": str(root)}, request_width=768, request_height=1344, request_num_frames=243)
        self.runner.load_vae.return_value = (Mock(cpu_offload=False), Mock())
        self.runner._prepare_references.side_effect = self._references
        self.runner._encode_references.side_effect = self._encode
        self.encoder = Mock()
        self.encoder.infer.return_value = {"prompt_embeds": torch.ones(2, 8), "text_token_tags": torch.zeros(2, dtype=torch.long)}
        self.runner.load_text_encoder.return_value = [self.encoder]

    def _references(self, sources, *, audio_sampling_rate):
        self.assertEqual(audio_sampling_rate, 44100)
        refs = [MiniMaxH3PreparedReference("image", image=Image.new("RGB", (8, 8), color)) for color in sources["image"]]
        for clip in sources.get("video", []):
            refs.append(MiniMaxH3PreparedReference("video", frames=np.full((17, 8, 8, 3), int(clip), dtype=np.uint8)))
        return refs

    @staticmethod
    def _encode(refs):
        values = [ref.image.getpixel((0, 0))[0] if ref.kind == "image" else int(ref.frames[0, 0, 0, 0]) for ref in refs]
        return [torch.full((1, 24, 1, 4, 4), value, dtype=torch.float32) for value in values], []

    @patch("torch.cuda.is_available", return_value=False)
    def test_partial_reuse(self, _):
        def prepare(prompt, video):
            return prepare_conditions(self.runner, prompt, {"image": "red", "video": video}, self.cache, None)

        _, _, original = prepare("a", "1")
        self.assertEqual([ref.kind for ref in self.runner._encode_references.call_args.args[0]], ["image", "video"])
        refs, (latents, audio), restored = prepare("a", "1")
        self.runner.load_vae.assert_called_once()
        self.runner.load_text_encoder.assert_called_once()
        self.assertEqual(refs[1].block_timestamps, [0.25])
        self.assertEqual(refs[1].latent_height, 4)
        self.assertEqual(audio, [])
        self.assertTrue(torch.equal(restored["prompt_embeds"], original["prompt_embeds"]))

        prepare("b", "1")
        self.runner.load_vae.assert_called_once()
        self.assertEqual(self.runner.load_text_encoder.call_count, 2)
        _, (updated, _), _ = prepare("b", "2")
        self.assertEqual([ref.kind for ref in self.runner._encode_references.call_args.args[0]], ["video"])
        self.assertTrue(torch.equal(latents[0], updated[0]))
        self.assertTrue(torch.all(updated[1] == 2))
        self.assertEqual(self.runner.load_text_encoder.call_count, 3)

    @patch("torch.cuda.is_available", return_value=False)
    def test_image_only_references(self, _):
        prepare_conditions(self.runner, "a", {"image": "red"}, self.cache, None)
        refs, (latents, _), _ = prepare_conditions(self.runner, "a", {"image": ["blue", "red"]}, self.cache, None)
        self.runner._encode_references.assert_called_with([refs[0]])
        self.assertEqual([latent.mean().item() for latent in latents], [0, 255])
        self.assertEqual(self.runner.load_text_encoder.call_count, 2)

    def test_failed_encoder_transfer_releases_vaes(self):
        vae = Mock(cpu_offload=True, _cpu_weight_sources=None, encode_parallel=False)
        vae.decoder.block_offload_runner = None
        vae.encoder.to.side_effect = RuntimeError("transfer failed")
        self.runner.load_vae.return_value = (vae, Mock())
        with self.assertRaisesRegex(RuntimeError, "transfer failed"):
            prepare_conditions(self.runner, "a", {"image": "red"}, None, None)
        self.assertIsNone(self.runner.video_vae)
        self.assertIsNone(self.runner.audio_vae)
        self.runner.load_text_encoder.assert_not_called()

    def test_first_and_last_frames(self):
        frames = [Image.new("RGB", (8, 8), color) for color in ("red", "blue")]
        self.runner._encode_keyframes.return_value = [torch.zeros(1), torch.ones(1)]
        latents, _ = prepare_keyframes(self.runner, "a", frames)
        self.assertIs(latents, self.runner._encode_keyframes.return_value)
        self.runner._encode_keyframes.assert_called_once_with(frames)
        self.encoder.infer.assert_called_once_with("a", image_list=frames)
        self.assertIsNone(self.runner.video_vae)
        self.assertIsNone(self.runner.audio_vae)
