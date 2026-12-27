# SPDX-License-Identifier: Apache-2.0
"""Exercise sparse selection, padding and the sink on one Hopper GPU."""

import math
import unittest

import torch
import triton


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0) and torch.cuda.get_device_properties(0).multi_processor_count == 132, "Requires a 132-SM H100")
class TestSparseSage2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.uint8, device="cuda"))

    def test_mask_and_output(self):
        from lightx2v_kernel.nvidia.triton.sage_attn2_sparse import sage_attn2_sparse, select_blocks

        generator = torch.Generator(device="cuda").manual_seed(42)
        for length, rate in [(129, 0.95), (3073, 0.5), (4099, 0.8), (8191, 0.95), (8193, 0.0)]:
            with self.subTest(length=length, rate=rate):

                def rand(heads):
                    x = torch.randn((length + 7, heads, 128), dtype=torch.bfloat16, device="cuda", generator=generator)
                    x[length:].fill_(float("nan"))
                    return x

                q, k, v = rand(8), rand(1), rand(1)
                sinks = torch.linspace(-1, 1, 8, device=q.device) + math.log(length)
                ids = select_blocks(q[None, :length], k[None, :length], rate)
                ntiles = math.ceil(length / 128)
                self.assertEqual(ids.shape, (8, math.ceil(length / 192), ntiles - math.floor(rate * ntiles)))
                self.assertTrue((ids[..., -1] == ntiles - 1).all())
                self.assertTrue((ids[..., 1:] > ids[..., :-1]).all())
                self.assertTrue((ids >= 0).all())
                out = sage_attn2_sparse(q, k, v, sinks, length, 128**-0.5, sparsity=rate)
                self.assertTrue(out.isfinite().all())
                self.assertEqual(out[length:].count_nonzero(), 0)
                rows = torch.tensor([0, min(192, length - 1), length - 1], device=q.device)
                allowed = torch.zeros((8, len(rows), ntiles), device=q.device, dtype=torch.bool)
                allowed.scatter_(2, ids[:, rows // 192].long(), True)
                allowed = allowed.repeat_interleave(128, dim=-1)[:, :, :length]
                logits = q[rows].transpose(0, 1).float() @ k[:length, 0].float().T * 128**-0.5
                logits.masked_fill_(~allowed, -torch.inf)
                probs = torch.cat([logits, sinks[:, None, None].expand(-1, len(rows), 1)], dim=-1).softmax(-1)
                expected = probs[..., :-1] @ v[:length, 0].float()
                err = (out[rows].transpose(0, 1).float() - expected).norm() / expected.norm()
                self.assertLess(err.item(), 0.09)
