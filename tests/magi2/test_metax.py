# SPDX-License-Identifier: Apache-2.0
"""CPU checks for MAGI-2 topology, exchange order, and dense reconstruction."""

import ast
import importlib.util
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, local
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
NETWORK = ROOT / "lightx2v/models/networks/magi2"
METAX = ROOT / "lightx2v_platform/ops/magi2/metax_cuda"


def load(name):
    # Avoid initializing a device backend for CPU-only tests.
    spec = importlib.util.spec_from_file_location(name, METAX / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class C500Test(unittest.TestCase):
    def test_moe_chunk_budget(self):
        chunk_size = load("kernels").metax_moe_chunk_size
        w13 = torch.empty(256, 4096, 512, dtype=torch.bfloat16, device="meta")
        with patch.dict(os.environ):
            os.environ.pop("MAGI2_MOE_MAX_H_GB", None)
            self.assertEqual(chunk_size(w13, 8), 8192)
            self.assertEqual(chunk_size(w13, 4), 16384)
            self.assertEqual(chunk_size(w13[:, :2048], 8), 16384)
            for budget, expected in (("0.25", 4096), ("1", 16384), ("0.1", 1638)):
                os.environ["MAGI2_MOE_MAX_H_GB"] = budget
                self.assertEqual(chunk_size(w13, 8), expected)
            for budget in ("0", "-1", "1e-8", "nan", "inf", "invalid"):
                os.environ["MAGI2_MOE_MAX_H_GB"] = budget
                with self.assertRaisesRegex(ValueError, "MAGI2_MOE_MAX_H_GB"):
                    chunk_size(w13, 8)

    def test_config(self):
        runner = load("runner")

        def validate(config):
            runner.configure(config)
            size = config["parallel"].get("seq_p_size", 8)
            heads = runner.parallel_kv_heads(config, size, 8)
            self.assertEqual(heads % size, 0)
            return config["magi2_paired_kv"]

        cfg = json.loads((ROOT / "configs/magi2/platforms/metax_c500/magi2_c500_16gpu_sp16_ep16_offload.json").read_text())
        self.assertTrue(validate(cfg))
        self.assertTrue(cfg["use_compile"])
        self.assertFalse(cfg["vae_use_compile"])
        self.assertFalse(validate({"attn_type": "flash_attn3", "parallel": {"ep_chunk_size": 8}}))
        for key, value in (("ep_size", 8), ("ep_chunk_size", 128), ("ep_quant_scheme", "fp8"), ("seq_p_quant_scheme", "fp4"), ("ep_use_attn_mesh", "false")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(dict(cfg, parallel={**cfg["parallel"], key: value}))
        for key, value in (("dit_quantized", True), ("magi2_slot_graph", True), ("vae_use_compile", "false"), ("offload_sync_after_block", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate({**cfg, key: value})

    def test_schemas(self):
        def signatures(path):
            tree = ast.parse(path.read_text())
            return {n.name: n.args for n in tree.body if isinstance(n, ast.FunctionDef)}

        shared = signatures(NETWORK / "kernels.py")
        metax = signatures(METAX / "kernels.py")
        self.assertEqual(ast.dump(metax["magi2_mh_moe_ranked_op"]), ast.dump(shared["magi2_mh_moe_ranked_op"]))
        for name in ("mh_moe_ranked", "ep_moe_overlapped", "sink_attn_qkv"):
            real = shared["magi2_" + name + "_op"]
            self.assertFalse({"moe_backend", "ep_ulysses_key", "ep_kv_key", "kv_group_key"}.intersection(arg.arg for arg in real.args))
            self.assertEqual(ast.dump(real), ast.dump(shared["_magi2_" + name + "_fake"]))

    def test_short_router_tail(self):
        route = load("kernels")._route_chunk
        rng = torch.Generator().manual_seed(101)
        tokens = torch.randn(256, 1, 16, generator=rng).bfloat16()
        gate = torch.randn(32, 16, generator=rng)
        bias = torch.randn(32, generator=rng)
        full = route(tokens, gate, bias, 8, 5.16, True, 32)
        tail = route(tokens[:1], gate, bias, 8, 5.16, True, 32)
        for got, expected in zip(tail, full):
            torch.testing.assert_close(got, expected[:, :1], rtol=0, atol=0)


class Magi2ParallelTest(unittest.TestCase):
    def test_exchange(self):
        parallel = load("parallel")
        n = 16
        barrier = Barrier(n, timeout=15)
        shared = [None] * n
        owned = [None] * n
        thread = local()
        # Dispatch takes a transposed input. Return traffic writes a strided view.
        src = torch.arange(n * 5 * n * 2).view(n, 5, n, 1, 2).transpose(1, 2)
        dst = torch.full_like(src, -1)

        def collective(out, data, group, async_op=False):
            shared[thread.rank] = data.view(len(group), -1)
            barrier.wait()
            payload = torch.stack([shared[p][group.index(thread.rank)] for p in group])
            barrier.wait()

            def finish():
                out.view(len(group), -1).copy_(payload)

            if async_op:
                return SimpleNamespace(wait=finish)
            finish()

        def worker(rank):
            thread.rank = rank
            row = range(rank // 8 * 8, rank // 8 * 8 + 8)
            col = range(rank % 8, n, 8)
            owned[rank] = parallel.start_mesh_exchange(src[rank], row, col)()
            target = dst[rank]
            wait = parallel.start_mesh_exchange(owned[rank], row, col, target=target)
            self.assertTrue((dst[rank] == -1).all())
            self.assertIs(wait(), target)

        with patch.object(parallel.dist, "get_world_size", side_effect=len), patch.object(parallel.dist, "all_to_all_single", side_effect=collective), ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(worker, range(n)))
        self.assertTrue(torch.equal(torch.stack(owned), src.transpose(0, 1)))
        self.assertTrue(torch.equal(dst, src))

    def test_mesh_order(self):
        module = load("parallel")
        mesh = SimpleNamespace(mesh=torch.arange(16).view(2, 8), mesh_dim_names=("kv", "ulysses"), get_group=lambda key: key)
        with patch.object(module.dist, "get_process_group_ranks", return_value=list(range(16))):
            self.assertEqual(module.ep_mesh_groups(mesh, object()), ("ulysses", "kv"))
            mesh.mesh = mesh.mesh.flip(0)
            with self.assertRaises(ValueError):
                module.ep_mesh_groups(mesh, object())


def block(seed):
    g = torch.Generator().manual_seed(seed)

    def buf(m, n):
        return torch.randn(m, n, generator=g).bfloat16()

    leaves = [SimpleNamespace(weight=w, base_attrs=[("x", "weight", True)]) for w in (buf(12, 8).t(), buf(1, 8), buf(4, 6).t(), buf(2, 4).float(), buf(2, 4).view(2, 2, 2))]
    leaves.append(SimpleNamespace(tensor=buf(2, 4)))
    return SimpleNamespace(named_weight_leaves=lambda: enumerate(leaves), leaves=leaves)


class DenseShardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dense = load("dense_sharding")

    def test_roundtrip(self):
        for size in (2, 8, 16):
            with self.subTest(size=size):
                self._roundtrip(size)

    def _roundtrip(self, size):
        group = object()
        models = []
        for rank in range(size):
            with patch.object(self.dense.dist, "get_rank", return_value=rank), patch.object(self.dense.dist, "get_world_size", return_value=size):
                mgr = self.dense.DenseShardManager(group)
            blocks = {i: block(i) for i in range(2)}
            for i, b in blocks.items():
                mgr.shard(i, b)
            mgr.prepare()
            models.append((mgr, blocks))
        calls = []

        def gather(dst, src, group=None):
            self.assertIs(group, expected_group)
            calls.append(dst.data_ptr())
            self.assertTrue(src.is_contiguous())
            dst.copy_(torch.cat([m.shards[i] for m, _ in models]))

        expected_group = group
        with patch.object(self.dense.dist, "all_gather_into_tensor", side_effect=gather):
            for m, blocks in models:
                self.assertEqual(m.buffer.numel(), 128)
                for i in (1, 0, 1):
                    b = blocks[i]
                    saved = [leaf.weight for leaf in b.leaves[:5]]
                    self.assertEqual(sum(w.numel() for w in saved[:3]), 128 // size)
                    with self.assertRaisesRegex(RuntimeError, "synthetic failure"), m.materialize(i):
                        for a, ref in zip(b.leaves[:5], block(i).leaves[:5]):
                            self.assertEqual(a.weight.stride(), ref.weight.stride())
                            self.assertTrue(torch.equal(a.weight, ref.weight))
                        raise RuntimeError("synthetic failure")
                    self.assertTrue(all(a.weight is w for a, w in zip(b.leaves, saved)))
                self.assertEqual(len(set(calls[-3:])), 1)
            for m, _ in models:
                m.close()
                self.assertIsNone(m.buffer)
                self.assertFalse(m.shards)
            self.assertEqual(len(calls), size * 3)

    def test_config(self):
        cls = self.dense.DenseShardManager
        self.assertIsNone(cls.from_config({}, None))
        cfg = {"dense_weight_sharding": True, "cpu_offload": True, "offload_granularity": "block"}
        for opt in ({"cpu_offload": False}, {"offload_granularity": "model"}, {"dit_quantized": True}, {"dense_weight_sharding": 1}):
            with self.assertRaises(ValueError):
                cls.from_config(cfg | opt, object())
        with self.assertRaises(ValueError):
            cls.from_config(cfg, None)
        mesh = SimpleNamespace(get_group=lambda key: "eight" if key == "ulysses" else None)
        with patch.object(self.dense.dist, "get_rank", return_value=1), patch.object(self.dense.dist, "get_world_size", return_value=8):
            self.assertEqual(cls.from_config(cfg | {"magi2_attn_mesh": mesh}, "sp16").group, "eight")
            self.assertEqual(cls.from_config(cfg, "sp8").group, "sp8")

    def test_invalid(self):
        with patch.object(self.dense.dist, "get_rank", return_value=0), patch.object(self.dense.dist, "get_world_size", return_value=8):
            m = self.dense.DenseShardManager("local")
        m.prepare()
        self.assertIsNone(m.buffer)
        b = block(0)
        b.leaves[1].weight = torch.ones(1, 5, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            m.shard(0, b)
        self.assertEqual(b.leaves[0].weight.shape, (8, 12))


if __name__ == "__main__":
    unittest.main()
