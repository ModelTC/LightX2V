# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for SM90 routing and launch geometry after a WaveBalance transfer."""

import unittest
from unittest import mock

import torch
import triton
from lightx2v_kernel.nvidia.triton.sage_attn2 import sm90


class Sage2ClusterTest(unittest.TestCase):
    def test_cluster_slice(self):
        supported = tuple(map(int, triton.__version__.split(".")[:2])) >= (3, 9)
        # A donor can transfer a prefix aligned to 192 but not 384 rows.
        start = 33 * 192
        limit = sm90._CLUSTER_MIN_TOKENS
        # A helper may have only a few Q blocks, with full-length K/V.
        # The lengths immediately around the threshold can share the same padded size.
        for cluster, rows, kv_len, paired in [
            (False, 3071, limit + 1, False),
            (True, 3071, 65535, True),
            (True, 3073, 65535, True),
            (True, 33 * 192, 65535, False),
            (None, 3072, limit - 1, False),
            (None, 3072, limit, supported),
            (None, 3073, limit + 1, supported),
            (None, 33 * 192, limit + 1, False),
        ]:
            end = start + rows
            pad = (end + 191) // 192 * 192
            kv_pad = (kv_len + 127) // 128 * 128
            with (
                self.subTest(cluster=cluster, rows=rows, kv_len=kv_len),
                torch.device("meta"),
                mock.patch.object(sm90, "GlTD"),
                mock.patch.object(sm90, "StdTD"),
                mock.patch.object(sm90, "_sage2_sm90_gluon_3cons_kernel") as main,
                mock.patch.object(sm90, "_sage2_sm90_triton_splitk_kernel") as tail,
                mock.patch.object(sm90, "_sage2_triton_splitk_combine_kernel") as combine,
            ):
                state = {
                    "q_int8": torch.empty(8, pad, 128),
                    "k_int8": torch.empty(kv_pad, 128),
                    "v_fp8": torch.empty(128, kv_pad),
                    "qo_len": end,
                    "qo_pad_len": pad,
                    "kv_len": kv_len,
                    "num_k_blks": kv_pad // 128,
                    "Hq": 8,
                    "q_scale": None,
                    "k_scale": None,
                    "v_scale": None,
                    "lse_correction": None,
                    "sinks_f32": None,
                }
                out = torch.empty(1, rows, 8, 128)
                if cluster and not supported:
                    with self.assertRaisesRegex(RuntimeError, "Triton 3.9"):
                        sm90.launch_slice(state, out, start, end, cluster=True)
                    main.__getitem__.assert_not_called()
                    continue

                sm90.launch_slice(state, out, start, end, cluster=cluster)
                tiles = 16 if rows <= 3073 else 33
                ctas = 2 if paired else 1
                main.__getitem__.assert_called_once_with((tiles // ctas, 8))
                call = main.__getitem__.return_value.call_args
                self.assertEqual((call.kwargs["CLUSTER"], call.kwargs["num_ctas"]), (paired, ctas))
                single_stages = 3 if supported else 5
                self.assertEqual(call.kwargs["S"], 4 if paired else single_stages)
                self.assertEqual(call.args[11:13], (start, min(tiles * 192, rows)))
                q, k, v = sm90.GlTD.from_tensor.call_args_list
                self.assertEqual(q.args[1], [64 * ctas, 128])
                self.assertEqual(q.args[2].cga_layout, [[1, 0]] if paired else [])
                for desc in (k, v):
                    self.assertEqual(desc.args[2].cga_layout, [[0, 0]] if paired else [])
                if rows == 3073:
                    self.assertEqual(tail.__getitem__.return_value.call_args.args[7:9], (end - 1, 1))
                    self.assertEqual(combine.__getitem__.return_value.call_args.args[5].storage_offset(), 3072 * 8 * 128)
                else:
                    tail.__getitem__.assert_not_called()
                    combine.__getitem__.assert_not_called()


if __name__ == "__main__":
    unittest.main()
