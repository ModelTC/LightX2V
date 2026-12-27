# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of MAGI-2's sparse attention configuration and compiled dispatch."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from lightx2v.models.networks.magi2 import checkpoint_io, kernels
from lightx2v.models.runners.magi2 import config


class SparseSage2Test(unittest.TestCase):
    def load(self, sp=8, **kw):
        arch = SimpleNamespace(num_attention_heads=64, num_query_groups=8, moe_num_heads=16)
        with mock.patch.object(config, "_require_path", side_effect=lambda p, _: p), mock.patch.object(checkpoint_io, "resolve_magi2_arch_config", return_value=arch):
            return config.load_config({"model_path": "/mock", "attn_type": "sage_attn2_sparse", "parallel": {"seq_p_size": sp}, **kw})

    def test_config(self):
        cfg = self.load()
        self.assertEqual(cfg["sage2_sparsity"], 0.8)
        self.assertFalse(cfg["sage2_load_balance"])
        self.assertEqual(cfg["token_chunk_size"], 32768)
        self.assertTrue(self.load(attn_type="sage_attn2_triton")["sage2_load_balance"])
        for value in (0, 0.5, 0.734, 0.95):
            self.assertEqual(self.load(sage2_sparsity=value)["sage2_sparsity"], value)
        for value in (False, "0.8", None, -0.1, 0.2, 0.96, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "sage2_sparsity"):
                self.load(sage2_sparsity=value)
        with self.assertRaisesRegex(ValueError, "seq_p_size=8"):
            self.load(sp=4)

    def test_compiled_dispatch(self):
        # Stub QKV exchange and output exchange at the SP boundaries only.
        q = torch.zeros(16, 8, 128)
        k = torch.zeros(16, 1, 128)
        sinks = torch.zeros(8)
        sparse = mock.Mock(return_value=q)
        stub = torch.empty(2, 1)

        def op(x, sparsity):
            return kernels.magi2_sink_attn_qkv_op(x, stub, stub, stub, stub, stub, sinks, 13, 1, 64, 8, 128, 1e-6, 0.1, 0, "sage_attn2_sparse", None, 0, 127, False, sparsity)

        with (
            mock.patch.object(kernels, "_fused_qknorm_rope_sp_prep", return_value=(q, k, k)),
            mock.patch.object(kernels, "_fused_sp_out_gate", side_effect=lambda y, *_: y.reshape(2, -1)),
            mock.patch.object(kernels, "_ensure_triton_allocator"),
            mock.patch.object(kernels, "get_magi2_sage_attn2_sparse", return_value=sparse),
            mock.patch.object(kernels, "_run_sage_with_sinks", side_effect=AssertionError("unexpected dense fallback")),
        ):
            compiled = torch.compile(op, backend="eager", fullgraph=True)
            for target in (0.8, 0.0, 0.95):
                self.assertEqual(compiled(stub, target).shape, (2, 64 * 128))
                sparse.assert_called_with(q, k, k, sinks, 13, 0.1, sparsity=target)
            self.assertEqual(sparse.call_count, 3)


if __name__ == "__main__":
    unittest.main()
