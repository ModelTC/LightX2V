# SPDX-License-Identifier: Apache-2.0

import unittest

import torch

from lightx2v_platform.ops import rocm_h3_gemm as gemm


def unpack(x):
    m, k = x.shape
    return x.view(m // 128, k // 16, 128, 16).transpose(1, 2).reshape(m, k)


class TestPanels(unittest.TestCase):
    def test_noncontiguous_and_partial(self):
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(32, 129, dtype=dtype).T
            y = unpack(gemm.tile(x))
            self.assertTrue(torch.equal(y[:129], x))
            self.assertEqual(y[129:].count_nonzero().item(), 0)

    def test_paired_weights(self):
        w = torch.randn(512, 32, dtype=torch.bfloat16)
        packed = unpack(gemm.tile(w, pair=True))
        value, gate = w.chunk(2)
        for i, panel in enumerate(packed.split(128)):
            self.assertTrue(torch.equal(panel[:64], value[64 * i : 64 * (i + 1)]))
            self.assertTrue(torch.equal(panel[64:], gate[64 * i : 64 * (i + 1)]))
        with self.assertRaises(ValueError):
            gemm.tile(w[:64], pair=True)


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151", "requires gfx1151")
class TestProjections(unittest.TestCase):
    @torch.no_grad()
    def test_projections(self):
        with torch.cuda.stream(torch.cuda.Stream(device=0)):
            for dtype, shapes in gemm._SHAPES.items():
                for mode, k, n in sorted(shapes):
                    with self.subTest(dtype=dtype, mode=mode, k=k, n=n):
                        self._check(dtype, mode, k, n)

    def _check(self, dtype, mode, k, n):
        # Cross a panel boundary and end mid-wave.
        m = 137
        rows = n * (2 if mode == 1 else 1)
        x = torch.randn(m, k, device="cuda:0", dtype=dtype)
        w = x.new_zeros(rows, k)
        i = torch.arange(rows, device=x.device)
        columns = (i * 197 + 33) % k
        w[i, columns] = 1
        expected = x.index_select(1, columns)
        bias = None
        residual = None
        if dtype == torch.float16:
            bias = (i % 17).to(dtype) / 16
            # Near cancellation, the hardware dot product followed by FP32
            # bias addition can differ from indexing followed by an FP16 add.
            expected = torch.nn.functional.linear(x, w, bias)
        elif mode == 2 and n == 5376:
            r = torch.randn_like(expected)
            gate = torch.randn((3, 6 * n), dtype=dtype, device=x.device)[:, 2 * n : 3 * n]
            idx = (i[:m] % 3).int()
            residual = r, gate, idx
            product = expected.float() * gate[idx].float()
            expected = (r.float() + product).to(dtype) if k == 7168 else r + product.to(dtype)

        result = gemm.run(gemm.tile(x), gemm.tile(w, pair=mode == 1), m, mode, bias, residual=residual)
        if mode == 1:
            value, gate = expected.float().chunk(2, dim=-1)
            expected = (torch.nn.functional.silu(gate) * value).to(dtype)
            result = unpack(result)
            self.assertEqual(result[m:].count_nonzero().item(), 0)
            torch.testing.assert_close(result[:m], expected, rtol=torch.finfo(dtype).eps, atol=1e-7)
        else:
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
