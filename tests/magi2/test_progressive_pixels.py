# SPDX-License-Identifier: Apache-2.0
"""CPU checks for MAGI-2 pixel-domain refinement without loading VAE weights."""

import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F


class ProgressivePixelsTest(unittest.TestCase):
    @patch.dict(os.environ, SKIP_PLATFORM_CHECK="1")
    def setUp(self):
        from lightx2v.models.video_encoders.hf.magi2 import Magi2WanImageVAE

        with patch("lightx2v.models.video_encoders.hf.magi2.turbo_vae._load_wan_vae"):
            self.codec = Magi2WanImageVAE(vae_pth="unused", device=torch.device("cpu"))
        self.codec.vae.dtype = torch.bfloat16

    def test_spatial_resize_preserves_every_frame(self):
        # Include a single frame, a one-frame final batch, and 5s / 10s clips at 25 fps.
        for count in (1, 17, 125, 249):
            with self.subTest(count=count):
                frames = torch.arange(count * 3 * 4 * 3).reshape(count, 3, 4, 3).byte()
                frames[:, :, :, 0] = torch.arange(count, dtype=torch.uint8)[:, None, None]
                if count > 1:
                    frames[0].zero_()
                    frames[-1].fill_(255)
                encode = self.codec.vae.encode
                encode.reset_mock()
                encode.return_value = torch.ones((1 + (count - 1) // 4, 48, 1, 2), dtype=torch.bfloat16).transpose(0, 1)
                latent = self.codec.encode_refinement(frames, width=32, height=16)

                encode.assert_called_once()
                pixels = encode.call_args.args[0]
                self.assertEqual(pixels.shape, (1, 3, count, 16, 32))
                expected = F.interpolate(frames.float().permute(0, 3, 1, 2), size=(16, 32), mode="bilinear", align_corners=False)
                torch.testing.assert_close(pixels[0].transpose(0, 1), (expected / 127.5 - 1.0).bfloat16())
                torch.testing.assert_close(latent, encode.return_value.float())
                self.assertTrue(latent.is_contiguous())

    def test_invalid_input_lengths(self):
        for count in (0, 2, 3, 4, 250):
            frames = torch.zeros((count, 4, 4, 3), dtype=torch.uint8)
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.codec.encode_refinement(frames, width=16, height=16)
        self.codec.vae.encode.assert_not_called()
