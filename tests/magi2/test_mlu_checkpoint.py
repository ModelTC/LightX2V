# SPDX-License-Identifier: Apache-2.0
"""CPU checks for stacked MAGI-2 checkpoint reads and file lifetimes."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import torch


@unittest.skipUnless(importlib.util.find_spec("safetensors") and importlib.util.find_spec("loguru"), "requires safetensors and loguru")
class MluCheckpointTest(unittest.TestCase):
    @patch.dict(os.environ, SKIP_PLATFORM_CHECK="1")
    def test_prefetch_closes_both_files_on_consumer_error(self):
        from safetensors.torch import save_file

        from lightx2v_platform.ops.magi2.cambricon_mlu import safetensors_prefetch as prefetch

        opened = {}
        ready = Event()

        def stage(path, readers):
            fd = opened[path] = os.open(path, os.O_RDONLY)
            if len(opened) == 2:
                ready.set()
            return fd

        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / f"{i}.safetensors" for i in range(2)]
            for i, path in enumerate(paths):
                save_file({"x": torch.tensor([i])}, path)
            # Simulate the Linux staging step with real file descriptors on any CPU.
            with patch.object(prefetch, "_DIRECT_IO_SUPPORTED", True), patch.object(prefetch, "_direct_stage", stage):
                with self.assertRaisesRegex(RuntimeError, "consumer failed"), prefetch.staged_files(paths, readers=1) as open_file:
                    with open_file(paths[0], framework="pt") as handle:
                        self.assertTrue(ready.wait(10))
                        self.assertEqual(handle.get_tensor("x").item(), 0)
                        raise RuntimeError("consumer failed")
            for fd in opened.values():
                with self.assertRaises(OSError):
                    os.fstat(fd)

    @patch.dict(os.environ, SKIP_PLATFORM_CHECK="1")
    def test_stacked_projection_and_expert_rows(self):
        from safetensors.torch import save_file

        from lightx2v.models.networks.magi2.checkpoint_io import Magi2ExpertShard, stream_magi2_units
        from lightx2v_platform.ops.magi2.cambricon_mlu import checkpoint

        # The two groups own opposite halves. FP32 sinks remain replicated.
        arch = SimpleNamespace(mm_layers=(), num_modality=1)
        shard = Magi2ExpertShard(ep_size=2, ep_rank=0, num_heads=4, num_experts=2)
        with patch.object(checkpoint.dist, "get_rank", return_value=1), patch.object(checkpoint.dist, "get_world_size", return_value=2):
            reader = checkpoint.MluCheckpoint({}, shard, sp_group=None, linear_group=object(), arch=arch, unpinned_cpu=True)
        gate_up = torch.arange(32).bfloat16().reshape(8, 4)
        experts = torch.arange(64).bfloat16().reshape(8, 4, 2)
        sinks = torch.arange(4).float()
        tensors = {"block.layers.0.mlp.gate_up_proj.weight": gate_up, "block.layers.0.mlp.moe_mlp.W_gate_up": experts, "block.layers.0.attention.sinks": sinks}
        with tempfile.TemporaryDirectory() as root:
            save_file(tensors, Path(root) / "model.safetensors")
            self.assertEqual(checkpoint.checkpoint_weight_sizes(root, shard, 2), (0, {0: gate_up.nbytes // 2 + experts.nbytes // 2 + sinks.nbytes}))
            units = stream_magi2_units(
                checkpoint_dir=root,
                mode="official",
                arch_config=arch,
                shard=shard,
                param_dtype=torch.bfloat16,
                device=torch.device("cpu"),
                resident_block_indices=None,
                adapters_on_device=None,
                pin_cpu=False,
                checkpoint_adapter=reader,
            )
            block = dict(units)["blocks.0"]
            torch.testing.assert_close(block["blocks.0.mlp.up_gate_proj.weight"], gate_up[[2, 6, 3, 7]])
            torch.testing.assert_close(block["blocks.0.mlp.moe_mlp.experts.w13_weight"], experts[:4])
            torch.testing.assert_close(block["blocks.0.attention.attn.sinks"], sinks.unsqueeze(0))

    @patch.dict(os.environ, SKIP_PLATFORM_CHECK="1")
    def test_sharded_gate_up_matches_native_interleaving(self):
        from safetensors.torch import save_file

        from lightx2v.models.networks.magi2.checkpoint_io import Magi2ExpertShard, stream_magi2_units
        from lightx2v_platform.ops.magi2.cambricon_mlu import checkpoint

        arch = SimpleNamespace(mm_layers=(0,), num_modality=3)
        shard = Magi2ExpertShard(ep_size=1, ep_rank=0, num_heads=4, num_experts=2)
        # Nine rows per rank for MM projections. Some shards begin on an up
        # row, end on a gate row, or contain parts of two different modalities.
        tensors = {
            "block.layers.0.mlp.gate_up_proj.weight": torch.arange(108).reshape(36, 3).bfloat16(),
            "block.layers.1.mlp.gate_up_proj.weight": torch.arange(36).reshape(12, 3).bfloat16(),
            "block.layers.2.mlp.shared_gate_up_proj.weight": torch.arange(24).reshape(12, 2).bfloat16(),
            "block.layers.2.mlp.modality_gate_up_proj.weight": torch.arange(72).reshape(36, 2).bfloat16(),
            "block.layers.2.mlp.shared_down_proj.weight": torch.arange(48).reshape(12, 4).bfloat16(),
        }

        def load(reader):
            units = stream_magi2_units(
                checkpoint_dir=root,
                mode="official",
                arch_config=arch,
                shard=shard,
                param_dtype=torch.bfloat16,
                device=torch.device("cpu"),
                resident_block_indices=None,
                adapters_on_device=None,
                pin_cpu=False,
                checkpoint_adapter=reader,
            )
            return {name: tensor for _, unit in units for name, tensor in unit.items()}

        with tempfile.TemporaryDirectory() as root:
            save_file(tensors, Path(root) / "model.safetensors")
            reference = load(None)
            full = load(checkpoint.MluCheckpoint({}, shard, sp_group=None, linear_group=None, arch=arch, unpinned_cpu=True))
            ranks = []
            for rank in range(4):
                with patch.object(checkpoint.dist, "get_rank", return_value=rank), patch.object(checkpoint.dist, "get_world_size", return_value=4):
                    reader = checkpoint.MluCheckpoint({}, shard, sp_group=None, linear_group=object(), arch=arch, unpinned_cpu=True)
                ranks.append(load(reader))
            for name, expected in reference.items():
                with self.subTest(name=name):
                    torch.testing.assert_close(full[name], expected, rtol=0, atol=0)
                    torch.testing.assert_close(torch.cat([part[name] for part in ranks]), expected, rtol=0, atol=0)
