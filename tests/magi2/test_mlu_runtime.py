# SPDX-License-Identifier: Apache-2.0
"""Check MLU590 deployment options and device dispatch without checkpoints."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

PRESET = Path(__file__).resolve().parents[2] / "configs/magi2/platforms/mlu590/magi2_8gpu.json"


@patch.dict(os.environ, SKIP_PLATFORM_CHECK="1", LOCAL_WORLD_SIZE="8")
class MluRuntimeTest(unittest.TestCase):
    def test_platform_selection(self):
        from lightx2v_platform.ops import magi2
        from lightx2v_platform.ops.magi2 import cambricon_mlu
        from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

        config = json.loads(PRESET.read_text())
        with patch.object(magi2, "backend", None):
            self.assertIsNone(magi2.get_extension("weights", "dense_weights"))
            self.assertIsNone(magi2.get_extension("runner", "load_model"))
            with self.assertRaisesRegex(ValueError, "weight_layout"):
                magi2.configure(config)

        with patch.object(magi2, "backend", cambricon_mlu), patch.dict(PLATFORM_ATTN_WEIGHT_REGISTER, mlu_flash_attn=Mock(spec=["apply_with_lse"])):
            self.assertIs(magi2.get_extension("runner", "load_model"), cambricon_mlu.runner.load_model)
            magi2.configure(config)
            parallel = config["parallel"]
            self.assertEqual(cambricon_mlu.runner.parallel_kv_heads(config, parallel["seq_p_size"], 8), 8)
            for options in ({"token_chunk_size": 32}, {"use_compile": True}, {"magi2_pin_cpu_weights": False}, {"magi2_direct_io_workers": -1}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    magi2.configure(config | options)
            for options in ({"ep_size": 4}, {"seq_p_quant_scheme": "fp8"}, {"seq_p_attn_type": "ring"}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    cambricon_mlu.runner.parallel_kv_heads(config | {"parallel": parallel | options}, 8, 8)
            with patch.dict(os.environ, LOCAL_WORLD_SIZE="4"), self.assertRaisesRegex(ValueError, "node-local"):
                cambricon_mlu.runner.parallel_kv_heads(config, 8, 8)

    def test_release_slots_preserves_decoder_inputs(self):
        from lightx2v_platform.ops.magi2.cambricon_mlu.runner import BlockOffloadStages

        runner = Mock()
        stages = BlockOffloadStages(runner)
        text = stages.encode_text("test", [], None)
        self.assertIs(stages.load_dit(text), runner._encode_text.return_value)
        runner.model.release_block_buffers.assert_not_called()
        video, audio = torch.zeros(1), torch.ones(1)
        frames, latents = stages.load_decoder("turbo", video, audio)
        self.assertIs(frames, video)
        self.assertIs(latents, audio)
        runner.model.release_block_buffers.assert_called_once_with()

    def test_flash_attention_sinks_and_padding(self):
        from lightx2v_platform.ops.magi2.cambricon_mlu import kernels

        # Each head has two live keys with zero logits and one virtual sink.
        q = torch.zeros(3, 2, 4, dtype=torch.bfloat16)
        sinks = torch.tensor([0.0, 2.0]).log()
        output = torch.ones(2, 8, dtype=q.dtype)
        lse = torch.full((2, 2), 2.0).log()
        with patch.object(kernels, "_flash_attention") as flash:
            flash.return_value.apply_with_lse.return_value = output, lse
            result = kernels.flash_with_sinks(q, q, q, sinks, 2, 0.5)
            self.assertEqual(flash.return_value.apply_with_lse.call_args.args[0].shape[0], 2)
        expected = torch.zeros_like(q)
        expected[:2, 0] = 1.0
        expected[:2, 1] = 0.5
        torch.testing.assert_close(result, expected)
