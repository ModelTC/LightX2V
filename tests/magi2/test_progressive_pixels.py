# SPDX-License-Identifier: Apache-2.0
"""CPU checks for MAGI-2 pixel-domain refinement without loading VAE weights."""

import os
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F


class ProgressivePixelsTest(unittest.TestCase):
    @patch.dict(os.environ, SKIP_PLATFORM_CHECK="1")
    def setUp(self):
        from lightx2v.models.video_encoders.hf.magi2 import Magi2WanImageVAE

        with patch("lightx2v.models.video_encoders.hf.magi2.turbo_vae._load_wan_vae"):
            self.codec = Magi2WanImageVAE(vae_pth="unused", device=torch.device("cpu"))
        self.codec.vae.dtype = torch.bfloat16

    def test_resize_and_interpolate_at_25_fps(self):
        # 10s, a cropped 5s clip, a final batch with one anchor, and a single frame.
        for source_count, count in ((125, 249), (65, 125), (17, 33), (1, 1)):
            with self.subTest(source_count=source_count, count=count):
                frames = torch.arange(source_count * 3 * 4 * 3).reshape(source_count, 3, 4, 3).byte()
                encode = self.codec.vae.encode
                encode.reset_mock()
                encode.return_value = torch.ones((1 + (count - 1) // 4, 48, 1, 2), dtype=torch.bfloat16).transpose(0, 1)
                # Use a nonlinear result so an arithmetic midpoint cannot pass as a RIFE prediction.
                rife = Mock(side_effect=torch.mul)
                latent = self.codec.encode_refinement(frames, width=32, height=16, num_frames=count, rife=rife)

                anchors = F.interpolate(frames.float().permute(0, 3, 1, 2), size=(16, 32), mode="bilinear", align_corners=False)
                anchors = anchors[: count // 2 + 1] / 255.0
                pairs = len(anchors) - 1
                self.assertEqual(rife.call_count, (pairs + 3) // 4)
                for i, call in enumerate(rife.call_args_list):
                    left, right = call.args
                    start = 4 * i
                    end = min(start + 4, pairs)
                    torch.testing.assert_close(left, anchors[start:end])
                    torch.testing.assert_close(right, anchors[start + 1 : end + 1])

                encode.assert_called_once()
                pixels = encode.call_args.args[0]
                self.assertEqual(pixels.shape, (1, 3, count, 16, 32))
                self.assertEqual(pixels.dtype, torch.bfloat16)
                clip = pixels[0].transpose(0, 1)
                torch.testing.assert_close(clip[::2], (anchors * 2.0 - 1.0).bfloat16())
                torch.testing.assert_close(clip[1::2], (anchors[:-1] * anchors[1:] * 2.0 - 1.0).bfloat16())
                torch.testing.assert_close(latent, encode.return_value.float())
                self.assertTrue(latent.is_contiguous())

    def test_invalid_target_lengths(self):
        frames = torch.zeros((3, 4, 4, 3), dtype=torch.uint8)
        rife = Mock()
        for count in (0, 3, 9):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.codec.encode_refinement(frames, width=16, height=16, num_frames=count, rife=rife)
        rife.assert_not_called()
        self.codec.vae.encode.assert_not_called()

    @torch.no_grad()
    def test_rife_motion_and_padding(self):
        from lightx2v.models.video_encoders.hf.magi2.rife import _RIFE

        # Force the last flow update to sample one pixel left and right, with equal weights.
        # Each output channel has four subpixels before PixelShuffle.
        model = _RIFE().eval()
        for param in model.parameters():
            param.zero_()
        bias = model.block4.lastconv[0].bias
        bias[0:4].fill_(-1)
        bias[8:12].fill_(1)
        left = torch.zeros(2, 3, 45, 80)
        left[:, :, 12:16, 20:24] = 1
        right = left.roll(2, dims=-1)
        torch.testing.assert_close(model(left, right), left.roll(1, dims=-1), atol=1e-5, rtol=0)
