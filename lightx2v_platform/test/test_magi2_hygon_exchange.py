# SPDX-License-Identifier: Apache-2.0
"""Exact CPU/Gloo checks for BW1000 SP16 and EP16. Set SKIP_PLATFORM_CHECK=1."""

import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from lightx2v_platform.ops.a2a.hygon_dcu import HygonMagi2Exchange


def _run_gloo(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, world_size=16, rank=rank, timeout=timedelta(seconds=45))
    try:
        exchange = HygonMagi2Exchange(dist.group.WORLD, "split")
        # Exercise a contiguous SP buffer and a strided EP dispatch/return.
        tokens = torch.arange(7 * 16 * 128, dtype=torch.int32).add_(rank * 1337).short().view(torch.bfloat16).reshape(7, 16, 1, 128)
        send = tokens.transpose(0, 1)
        reference = torch.empty_like(send.contiguous())
        dist.all_to_all_single(reference, send.contiguous())
        k, v = exchange.gather_kv(tokens[:, rank], tokens[:, (rank + 1) % 16])
        for offset, joined in enumerate((k, v)):
            assert joined.is_contiguous()
            for host, half in enumerate(joined.chunk(2)):
                source = rank % 8 + host * 8
                expected = torch.arange(7 * 16 * 128, dtype=torch.int32).add_(source * 1337).short().reshape_as(tokens)
                assert torch.equal(half.view(torch.int16), expected[:, (source + offset) % 16])

        for mode in ("split", "packed", "hybrid", "kv"):
            exchange.mode = mode
            result = exchange.start(send.contiguous())()
            assert torch.equal(result.view(torch.int16), reference.view(torch.int16))
            # Queue multiple differently sized chunks before consuming the first.
            chunks = [exchange.start(part) for part in send.split(4, dim=1)]
            out = torch.empty_like(tokens)
            for receive, target in zip(chunks, out.split(4)):
                chunk = receive()
                exchange.start(chunk, target=target.transpose(0, 1))()
            assert torch.equal(out.view(torch.int16), tokens.view(torch.int16))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available() or sys.platform == "win32", reason="requires Gloo and POSIX processes")
def test_hierarchical_two_hosts(tmp_path):
    torch.multiprocessing.start_processes(_run_gloo, args=((tmp_path / "store").as_uri(),), nprocs=16, start_method="fork")


def test_bad_mode():
    with pytest.raises(ValueError, match="mode"):
        HygonMagi2Exchange(None, "unknown")


def test_sp16_topology(monkeypatch, tmp_path):
    from lightx2v.models.networks.magi2 import checkpoint_io
    from lightx2v.models.networks.magi2.arch_config import Magi2ArchConfig
    from lightx2v.models.runners.magi2 import config
    from lightx2v_platform.ops import magi2
    from lightx2v_platform.ops.magi2 import hygon_dcu

    monkeypatch.setattr(config, "_require_path", lambda path, label: path)
    monkeypatch.setattr(config, "merge_config", lambda defaults, deployment: defaults | deployment)
    monkeypatch.setattr(checkpoint_io, "resolve_magi2_arch_config", lambda *_: Magi2ArchConfig())

    def load(attention="flash_attn_hygon_dcu", **options):
        parallel = dict({"seq_p_size": 16, "hygon_all_to_all": "hybrid"}, **options)
        return config.load_config({"model_path": str(tmp_path), "attn_type": attention, "parallel": parallel})["parallel"]

    monkeypatch.setattr(magi2, "backend", None)
    with pytest.raises(ValueError, match="attn_type"):
        load()
    with pytest.raises(ValueError, match="magi2_reference_precision"):
        magi2.configure({"magi2_reference_precision": True})

    monkeypatch.setattr(magi2, "backend", hygon_dcu)
    magi2.configure({"magi2_reference_precision": True})
    assert load()["ep_size"] == 16
    assert load(hygon_all_to_all="kv")["ep_size"] == 16
    with pytest.raises(ValueError, match="SP=EP=16"):
        load(seq_p_size=8, hygon_all_to_all="kv")
    assert load(seq_p_size=8, hygon_all_to_all="flat")["ep_size"] == 8
    with pytest.raises(ValueError, match="num_query_groups"):
        load("flash_attn3", hygon_all_to_all="flat")
    with pytest.raises(ValueError, match="SP=EP=16"):
        load(ep_size=8)
    with pytest.raises(ValueError, match="unquantized"):
        load(ep_quant_scheme="fp8")
    with pytest.raises(ValueError, match="hygon_all_to_all"):
        load(hygon_all_to_all="unknown")


@pytest.mark.parametrize("ranks", [4, 8, 16])
def test_gqa_head_ownership(monkeypatch, ranks):
    pytest.importorskip("triton")
    from lightx2v.models.networks.magi2 import kernels

    q, k, v = [torch.randn(5, heads, 128) for heads in (64, 8, 8)]
    monkeypatch.setattr(dist, "get_world_size", lambda group: ranks)
    monkeypatch.setattr(kernels, "_sp_exchange", lambda send, *args: send)
    # Identity collective exposes the destination-major send layout.
    actual = kernels._ulysses_packed_qkv_a2a(q, k, v, None)
    for got, x in zip(actual, (q, k, v)):
        repeated = x.repeat_interleave(max(1, ranks // x.size(1)), dim=1)
        expected = torch.cat(repeated.chunk(ranks, dim=1), dim=0)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton-capable accelerator")
def test_triton_packs_sp16_like_sp8():
    pytest.importorskip("triton")
    from lightx2v.models.networks.magi2.kernels import _pack_sp_heads

    tokens = 17
    qkv = torch.randn(tokens, (64 + 16) * 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(2, 3, 128, device="cuda", dtype=torch.bfloat16)
    rope = torch.randn(tokens, 96, device="cuda")
    ids = torch.arange(tokens, device="cuda") % 3
    args = (qkv, *weights, rope, ids, 3, 64, 8, 128, 1e-6)
    packed8 = _pack_sp_heads(*args, 8)
    packed16 = _pack_sp_heads(*args, 16)
    for packed in (packed8, packed16):
        sliced = torch.full_like(packed, float("nan"))
        for rows in (slice(0, 16), slice(16, 17)):
            _pack_sp_heads(qkv[rows], *weights, rope[rows], ids[rows], 3, 64, 8, 128, 1e-6, len(packed), out=sliced[:, rows])
        torch.testing.assert_close(sliced, packed, rtol=0, atol=0)
    for lane in range(2):
        torch.testing.assert_close(packed16[lane::2, :, :4], packed8[:, :, lane * 4 : lane * 4 + 4], rtol=0, atol=0)
        torch.testing.assert_close(packed16[lane::2, :, 4:], packed8[:, :, 8:], rtol=0, atol=0)


class _ReferenceAttention:
    @staticmethod
    def apply_with_lse(q, k, v, scale):
        # Accumulate in FP64 so CPU GEMM tiling for differently sized Q
        # partitions does not affect rounding to the DTK output dtypes.
        repeat = q.size(1) // k.size(1)
        scores = torch.einsum("qhd,khd->hqk", q.double(), k.repeat_interleave(repeat, 1).double()) * scale
        out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.repeat_interleave(repeat, 1).double())
        return out.to(q.dtype).flatten(1), scores.logsumexp(-1).float().T


def _run_attention(rank, url):
    from lightx2v.common.ops.attn.ulysses_a2a_quant import start_exchange
    from lightx2v.models.networks.magi2 import kernels as shared
    from lightx2v_platform.base.global_var import PLATFORM
    from lightx2v_platform.ops.magi2.hygon_dcu import kernels
    from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, world_size=16, rank=rank, timeout=timedelta(seconds=45))
    try:
        backend = "flash_attn_hygon_dcu"
        PLATFORM_ATTN_WEIGHT_REGISTER[backend] = _ReferenceAttention
        flat_key = shared.register_process_group(dist.group.WORLD)
        hybrid_key = kernels.register_exchange(dist.group.WORLD, "hybrid")
        kv_key = kernels.register_exchange(dist.group.WORLD, "kv")
        assert len({flat_key, hybrid_key, kv_key}) == 3
        assert kernels.register_exchange(dist.group.WORLD, "kv") == kv_key
        assert kernels.get_ep_exchange(flat_key) is None
        assert shared.get_ep_exchange(flat_key) is start_exchange
        send = torch.arange(16) + 16 * rank
        dispatch = shared.get_ep_exchange(kv_key) if PLATFORM == "hygon_dcu" else kernels.get_ep_exchange(kv_key)
        assert torch.equal(dispatch(send, dist.group.WORLD, None)(), torch.arange(16) * 16 + rank)
        with pytest.raises(ValueError, match="unquantized"):
            dispatch(send, dist.group.WORLD, "fp8")
        rows, heads, kv_heads, dim = 3, 64, 8, 8
        length = rows * 16
        rng = torch.Generator().manual_seed(42)
        qkv = torch.randn(length, (heads + 2 * kv_heads) * dim, generator=rng).bfloat16()
        gate = torch.randn(length, heads, generator=rng).bfloat16()
        qn, kn = torch.randn(2, 3, dim, generator=rng).bfloat16()
        rope = torch.randn(length, 6, generator=rng)
        ids = torch.arange(length) % 3
        sinks = torch.randn(heads, generator=rng)
        shard = slice(rank * rows, (rank + 1) * rows)
        for valid in (length, length - 1, length - 11, length // 2, 1):
            args = sinks, valid, 3, heads, kv_heads, dim, 1e-6, dim**-0.5
            expected = kernels.hygon_attention(qkv, gate, qn, kn, rope, ids, *args, 0)
            for transport_key in (flat_key, hybrid_key, kv_key):
                got = kernels.hygon_attention(qkv[shard], gate[shard], qn, kn, rope[shard], ids[shard], *args, transport_key)
                torch.testing.assert_close(got, expected[shard], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available() or sys.platform == "win32", reason="requires Gloo and POSIX processes")
def test_kv_attention_padding_and_sinks(tmp_path):
    pytest.importorskip("triton")
    torch.multiprocessing.start_processes(_run_attention, args=((tmp_path / "store").as_uri(),), nprocs=16, start_method="fork")
