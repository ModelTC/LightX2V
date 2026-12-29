# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 attention indexing and dispatch checks without a checkpoint."""

import unittest
from types import SimpleNamespace

import torch

from lightx2v_platform.ops.rocm_h3_attention import _kernel, _rows, _selection, attention


class TestAttentionIndexing(unittest.TestCase):
    def test_cpu_fallback(self):
        x = torch.empty(1)
        with torch.no_grad():
            self.assertIsNone(attention(x, x, x, None, 0))

    def test_four_step_selection(self):
        layout = SimpleNamespace(video_indices=torch.empty(79632))
        scheduler = SimpleNamespace(layout=layout, num_condition_video_rows=7056)
        for step, expected in enumerate([(163, 549, 425), (163, 368, 323), (163, 322, 290), (163, 288, 266)]):
            scheduler.step_index = step
            self.assertEqual(_selection(82971, scheduler), expected)

    def test_image_only_prefix(self):
        # One image contributes 1008 rows, plus 1901 audio and text rows.
        scheduler = SimpleNamespace(step_index=0, layout=SimpleNamespace(video_indices=torch.empty(73584)), num_condition_video_rows=1008)
        self.assertEqual(_selection(75485, scheduler), (46, 432, 308))
        scheduler.layout.video_indices = torch.empty(8192)
        scheduler.num_condition_video_rows = 122 * 64
        scheduler.step_index = 3
        self.assertEqual(_selection(8192, scheduler), (122, 127, 127))
        scheduler.num_condition_video_rows += 64
        self.assertIsNone(_selection(8192, scheduler))

    def test_keyframe_budget_includes_prefix(self):
        scheduler = SimpleNamespace(layout=SimpleNamespace(video_indices=torch.empty(79632)), num_condition_video_rows=7056)
        for step, expected in enumerate([(163, 441, 300), (163, 234, 183), (163, 182, 168), (163, 168, 168)]):
            scheduler.step_index = step
            self.assertEqual(_selection(82971, scheduler, ref2av=False), expected)

    def test_launch_boundaries(self):
        def capture(grid, block, args):
            self.assertEqual((grid[1:], block), ((56, 1), (128, 1, 1)))
            first = args[5] // 64
            covered.extend(range(first, first + grid[0]))

        for n in (8192, 16385, 82971, 120000):
            covered = []
            split = n // 128 * 64
            for start, end in ((0, split), (split, n)):
                _rows(capture, None, None, None, None, start, end)
            self.assertEqual(covered, list(range((n + 63) // 64)))


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151", "requires gfx1151")
class TestAttentionKernels(unittest.TestCase):
    def test_bitmap_word_and_wave_boundaries(self):
        primary = torch.tensor([[1874, 0, 1024, 32, 1023, 31], [127, 1023, 65, 0, 4, 33]], device="cuda:0")
        tail = torch.tensor([[1025, 1, 63], [1874, 1024, 12]], device=primary.device)
        result = primary.new_empty((2, 9), dtype=torch.int32)
        sort = _kernel(primary.device, "sortset")
        self.assertIsNotNone(sort)
        sort(grid=(2, 1, 1), block=(128, 1, 1), args=[primary, tail, result, 6, 9])
        expected = torch.cat([t.sort(dim=1).values for t in (primary, tail)], dim=1)
        self.assertTrue(torch.equal(result, expected.int()))

    @torch.no_grad()
    def test_partial_panels_on_side_stream(self):
        # Every query sees the same value per channel, including the final
        # partial block. Distinct channels expose incorrect panel offsets.
        n = 8193
        with torch.cuda.stream(torch.cuda.Stream(device=0)):
            q = torch.zeros((n, 56, 128), dtype=torch.bfloat16, device="cuda:0")
            values = torch.arange(7168, device=q.device).remainder(251).to(q.dtype)
            v = values.view(1, 56, 128).expand_as(q).contiguous()
            scheduler = SimpleNamespace(step_index=0, layout=SimpleNamespace(video_indices=torch.empty(n - 64)), num_condition_video_rows=64)
            for sparse in (False, True):
                out = attention(q, q, v, scheduler, 2, sparse)
                self.assertIsNotNone(out)
                unpacked = out.view(-1, 448, 128, 16).transpose(1, 2).reshape(-1, 7168)
                self.assertEqual(unpacked.shape, (8320, 7168))
                self.assertEqual(unpacked[n:].count_nonzero().item(), 0)
                for chunk in unpacked[:n].split(1024):
                    torch.testing.assert_close(chunk, values.expand_as(chunk), rtol=0.01, atol=0)
