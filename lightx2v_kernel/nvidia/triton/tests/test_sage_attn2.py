# SPDX-License-Identifier: Apache-2.0
"""CPU tests for SM90 dispatch, split-K coverage and distributed payloads."""

import random
import unittest
from unittest import mock

import torch
from lightx2v_kernel_nvidia_triton import sage_attn2
from lightx2v_kernel_nvidia_triton.sage_attn2 import balance


class Sage2KernelTest(unittest.TestCase):
    def test_unsupported_hardware(self):
        q = mock.Mock(is_cuda=True)
        for info in [(80, 108), (90, 114), (100, 148), (120, 170)]:
            with mock.patch.object(sage_attn2, "get_device_info", return_value=info):
                self.assertFalse(sage_attn2.is_supported(q, None, None, None))

    def test_supported_layout(self):
        with torch.device("meta"):
            q = torch.empty(300000, 8, 128, dtype=torch.bfloat16)
            kv = torch.empty(300000, 1, 128, dtype=torch.bfloat16)
            sinks = torch.empty(8)
        with (
            mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
            mock.patch.object(sage_attn2, "get_device_info", return_value=(90, 132)),
        ):
            self.assertFalse(sage_attn2.is_supported(q, kv, kv, None))
            self.assertFalse(sage_attn2.is_supported(q, kv, kv.float(), sinks))
            self.assertFalse(sage_attn2.is_supported(q[:, :4], kv, kv, sinks))
            self.assertTrue(sage_attn2.is_supported(q, kv, kv, sinks))

    def test_gluon_tma_bindings(self):
        from lightx2v_kernel_nvidia_triton.compat.gluon import tma_load, tma_store
        from triton.experimental.gluon.language.nvidia.hopper import tma

        if hasattr(tma, "async_load"):
            self.assertIs(tma_load, tma.async_load)
            self.assertIs(tma_store, tma.async_store)
        else:
            self.assertIs(tma_load, tma.async_copy_global_to_shared)
            self.assertIs(tma_store, tma.async_copy_shared_to_global)

    def test_main_and_splitk_cover_each_row_once(self):
        from lightx2v_kernel_nvidia_triton.sage_attn2 import sm90

        for start, end in [(0, 678119), (3072, 678119), (0, 3072), (0, 12672), (0, 12673), (0, 12672 + 4 * 192)]:
            pad = (end + 191) // 192 * 192
            # Metadata-only tensors and mocked kernels exercise the actual host
            # slicing logic, including nonzero starts after a prefix transfer.
            with torch.device("meta"):
                state = dict(
                    q_int8=torch.empty(8, pad, 128),
                    k_int8=torch.empty(678144, 128),
                    v_fp8=torch.empty(128, 678144),
                    qo_len=end,
                    qo_pad_len=pad,
                    kv_len=678119,
                    num_k_blks=5298,
                    Hq=8,
                    q_scale=None,
                    k_scale=None,
                    v_scale=None,
                    lse_correction=None,
                    sinks_f32=None,
                )
                out = torch.empty(1, end - start, 8, 128)
            with (
                mock.patch.object(sm90, "GlTD"),
                mock.patch.object(sm90, "StdTD"),
                mock.patch.object(sm90, "_sage2_sm90_gluon_3cons_kernel") as main,
                mock.patch.object(sm90, "_sage2_sm90_triton_splitk_kernel") as tail,
                mock.patch.object(sm90, "_sage2_triton_splitk_combine_kernel") as combine,
            ):
                sm90.launch_slice(state, out, start, end)
                cursor = start
                for call in main.__getitem__.return_value.call_args_list:
                    self.assertEqual(call.args[11], cursor)
                    self.assertEqual(call.args[8].storage_offset(), (cursor - start) * 8 * 128)
                    cursor += call.args[12]
                    self.assertLessEqual(call.args[12], 12672)
                if cursor < end:
                    self.assertEqual(tail.__getitem__.return_value.call_args.args[7:9], (cursor, end - cursor))
                    args = combine.__getitem__.return_value.call_args.args
                    self.assertEqual(args[5].storage_offset(), (cursor - start) * 8 * 128)
                    self.assertEqual(args[6:8], (cursor, end - cursor))
                    self.assertLessEqual(end - cursor, 768)
                else:
                    self.assertEqual(cursor, end)
                    tail.__getitem__.assert_not_called()
                    combine.__getitem__.assert_not_called()
                if (start, end) == (0, 678119):
                    self.assertEqual(end - cursor, 167)

    def test_wave_plan(self):
        tokens = 678119
        for rates in ([9.0] * 8, [9.01] + [9.0] * 7, [float("nan")] + [9.0] * 7):
            self.assertEqual(balance.plan(rates, tokens), ([], [0] * 8))
        self.assertTrue(balance.plan([10.0] + [9.0] * 7, tokens)[0])
        rng = random.Random(2)
        for _ in range(200):
            rates = [rng.uniform(4, 13) for _ in range(8)]
            length = rng.randrange(300000, 1048577)
            transfers, delta = balance.plan(rates, length)
            self.assertEqual((transfers, delta), balance.plan(rates, length))
            self.assertEqual(sum(delta), 0)
            self.assertGreaterEqual(min(delta), -24)
            cursor, moved = [0] * 8, [0] * 8
            for donor, helper, start, end in transfers:
                self.assertLess(delta[donor], 0)
                self.assertGreater(delta[helper], 0)
                self.assertEqual(start, cursor[donor])
                self.assertLess(start, end)
                self.assertLess(end, length)
                self.assertEqual(end % 192, 0)
                waves = round(balance._waves(end - start))
                moved[donor] -= waves
                moved[helper] += waves
                cursor[donor] = end
            self.assertEqual(moved, delta)

    def test_donor_metadata_roundtrip(self):
        # Q and KV have different padded lengths. The receiving rank must use
        # the donor's scales, sink and correction, even for a nonzero Q offset.
        valid = 577
        state = dict(
            num_k_blks=5,
            kv_len=valid,
            kv_pad_len=640,
            qo_len=valid,
            qo_pad_len=768,
            q_int8=torch.randint(-127, 128, (8, 768, 128), dtype=torch.int8),
            k_int8=torch.randint(-127, 128, (640, 128), dtype=torch.int8),
            v_fp8=torch.randn(128, 640).to(torch.float8_e4m3fn),
            k_scale=torch.randn(5),
            v_scale=torch.randn(128),
            sinks_f32=torch.randn(8),
            q_scale=torch.randn(8, valid),
            lse_correction=torch.randn(8, valid),
        )
        send = balance._pack(state, 192, 576)
        recv = balance._receive_buffers(state, 384)
        for src, dst in zip(send, recv, strict=True):
            self.assertTrue(src.is_contiguous())
            self.assertEqual(src.shape, dst.shape)
            self.assertEqual(src.dtype, dst.dtype)
            dst.copy_(src)
        remote = balance._unpack(dict(num_k_blks=5, kv_len=valid, kv_pad_len=640), recv)
        self.assertEqual(remote["qo_len"], 384)
        self.assertEqual(remote["qo_pad_len"], 384)
        self.assertEqual(remote["kv_len"], valid)
        for key in ("k_int8", "k_scale", "v_scale", "sinks_f32"):
            self.assertTrue(torch.equal(remote[key], state[key]))
        self.assertTrue(torch.equal(remote["v_fp8"].view(torch.uint8), state["v_fp8"].view(torch.uint8)))
        for key in ("q_int8", "q_scale", "lse_correction"):
            self.assertTrue(torch.equal(remote[key], state[key][:, 192:576]))


if __name__ == "__main__":
    unittest.main()
