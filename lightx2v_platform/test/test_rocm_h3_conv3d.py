# SPDX-License-Identifier: Apache-2.0
"""Check the optional MiniMax-H3 encoder against PyTorch without a checkpoint."""

import unittest

import torch

from lightx2v_platform.ops.rocm_h3_conv3d import _SHAPES, causal_conv3d


class TestDispatch(unittest.TestCase):
    def test_cpu_falls_back(self):
        layer = torch.nn.Conv3d(2, 2, 3)
        with torch.no_grad():
            self.assertIsNone(causal_conv3d(layer, torch.empty(1, 2, 3, 4, 5)))


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151", "requires gfx1151")
class TestCausalConv3d(unittest.TestCase):
    def _case(self, channels, n, t, h, w):
        from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import MiniMaxH3VideoCausalConv3d

        layer = MiniMaxH3VideoCausalConv3d(channels, n, 3, spatial_padding=1, temporal_padding=2).to(device="cuda:0", dtype=torch.float16)
        return layer, torch.randn((1, channels, t, h, w), device="cuda:0", dtype=torch.float16)

    @torch.no_grad()
    def test_encoder_tiles(self):
        if torch.cuda.mem_get_info(0)[0] < 12 * 1024**3:
            self.skipTest("the PyTorch vol2col reference needs a large temporary buffer")
        for shape in sorted(_SHAPES):
            with self.subTest(shape=shape):
                layer, x = self._case(*shape)
                expected = layer(x)
                actual = causal_conv3d(layer, x)
                self.assertIsNotNone(actual)
                self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))
                del layer, x, expected, actual

    def test_fallbacks(self):
        layer, x = self._case(256, 256, 9, 64, 56)
        with torch.enable_grad():
            self.assertIsNone(causal_conv3d(layer, x))
        with torch.no_grad():
            for other in (x[:, :, :1].contiguous(), x.contiguous(memory_format=torch.channels_last_3d)):
                self.assertIsNone(causal_conv3d(layer, other))
                expected = layer(other)
                layer._conv_impl = causal_conv3d
                self.assertTrue(torch.equal(expected, layer(other)))
                layer._conv_impl = None
            layer.bias = None
            self.assertIsNone(causal_conv3d(layer, x))

    @torch.no_grad()
    def test_weight_update_on_side_stream(self):
        with torch.cuda.stream(torch.cuda.Stream(device=0)):
            layer, x = self._case(256, 256, 9, 64, 56)
            layer._conv_impl = causal_conv3d
            first = layer(x)
            layer.weight.zero_()
            second = layer(x)
            self.assertFalse(torch.equal(first, second))
            self.assertTrue(torch.equal(second, layer.bias.view(1, -1, 1, 1, 1).expand_as(second)))
