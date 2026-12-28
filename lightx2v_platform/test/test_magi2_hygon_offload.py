# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 EP shard layout and HIP host-cache lifetime. Set SKIP_PLATFORM_CHECK=1 on CPU."""

import mmap
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from safetensors.torch import save_file

from lightx2v.common.offload.shared_weight_map import consume_weight
from lightx2v.models.networks.magi2.arch_config import Magi2ArchConfig
from lightx2v.models.networks.magi2.checkpoint_io import Magi2ExpertShard, stream_magi2_units
from lightx2v_platform.ops.magi2.hygon_dcu.checkpoint import HygonCheckpoint
from lightx2v_platform.ops.offload import hygon_dcu


@pytest.fixture
def hip(monkeypatch):
    driver = Mock()
    driver.hipHostRegister.return_value = 0
    driver.hipHostUnregister.return_value = 0
    monkeypatch.setattr(hygon_dcu, "_load_hip", lambda: driver)
    monkeypatch.setattr(torch.cuda, "synchronize", driver.synchronize)
    monkeypatch.setattr(hygon_dcu.psutil, "virtual_memory", lambda: SimpleNamespace(available=2**40))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    return driver


@pytest.mark.parametrize("ep_size", [8, 16])
@pytest.mark.parametrize("pin_dense", [False, True])
def test_only_streamed_ep_rows_are_pinned(tmp_path, hip, ep_size, pin_dense):
    shard = Magi2ExpertShard(ep_size=ep_size, ep_rank=ep_size - 1, num_heads=16, num_experts=2)
    rows, width = 32, mmap.PAGESIZE // 32
    w13 = torch.randn(rows, 16, width).bfloat16()
    w2 = torch.randn(rows, width, 8).bfloat16()
    router = torch.randn(rows, width)
    projection = torch.randn(12, width).bfloat16()
    prefix = "block.layers.2.mlp.moe_mlp."
    save_file(
        {
            prefix + "W_gate_up": w13,
            prefix + "W_down": w2,
            prefix + "router.weight": router,
            "block.layers.2.attention.linear_qkv.weight": projection,
            "block.layers.3.mlp.moe_mlp.W_down": w2.clone(),
            "block.layers.3.attention.linear_qkv.weight": projection.clone(),
            "pre_adapter.norm.weight": torch.ones(width),
        },
        tmp_path / "model.safetensors",
    )
    start, end = shard.row_range
    expected = [torch.stack(w13[start:end].chunk(2, dim=1), dim=2).flatten(1, 2), w2[start:end]]
    size = sum(t.nbytes for t in expected)
    device = torch.device("cuda:0")
    cache = hygon_dcu.HygonHostCache(device, size)
    resident = frozenset({3})
    units = dict(
        stream_magi2_units(
            checkpoint_dir=str(tmp_path),
            mode="official",
            arch_config=Magi2ArchConfig(),
            shard=shard,
            param_dtype=torch.bfloat16,
            device=torch.device("meta"),
            resident_block_indices=resident,
            adapters_on_device=False,
            pin_cpu=False,
            checkpoint_adapter=HygonCheckpoint(cache, resident, pin_dense=pin_dense),
        )
    )
    assert cache.registered_bytes == size + cache.dense_bytes
    assert hip.hipHostRegister.call_count == 2 + int(pin_dense)
    assert units["blocks.3"]["blocks.3.mlp.moe_mlp.experts.w2"].is_meta
    for name, value in zip(("w13_weight", "w2"), expected):
        actual, adopted = consume_weight(units["blocks.2"], "blocks.2.mlp.moe_mlp.experts." + name)
        assert adopted and actual.is_contiguous()
        assert actual.data_ptr() % mmap.PAGESIZE == 0
        assert torch.equal(actual.view(torch.int16), value.view(torch.int16))
        hip.hipHostRegister.assert_any_call(actual.data_ptr(), actual.nbytes, 0)

    gate, _ = consume_weight(units["blocks.2"], "blocks.2.mlp.moe_mlp.router.gate")
    qkv, _ = consume_weight(units["blocks.2"], "blocks.2.attention.linear_qkv.weight")
    assert torch.equal(gate.view(torch.int32), router[start:end].view(torch.int32))
    assert torch.equal(qkv.view(torch.int16), projection.view(torch.int16))
    if pin_dense:
        ptr = gate.untyped_storage().data_ptr()
        assert qkv.untyped_storage().data_ptr() == ptr
        assert cache.dense_bytes == 2 * mmap.PAGESIZE
        hip.hipHostRegister.assert_any_call(ptr, cache.dense_bytes, 0)
    else:
        assert cache.dense_bytes == 0

    cache.close()
    cache.close()
    assert cache.registered_bytes == cache.dense_bytes == 0
    assert hip.mock_calls[2 + int(pin_dense)] == call.synchronize(device)
    assert hip.hipHostUnregister.call_count == 2 + int(pin_dense)


def test_dense_registration_failure_preserves_expert_cache(hip):
    hip.hipHostRegister.side_effect = [0, 2, 0]
    source = torch.ones(mmap.PAGESIZE // 2, dtype=torch.bfloat16)
    cache = hygon_dcu.HygonHostCache(torch.device("cuda:0"), 2 * source.nbytes)
    first = cache.materialize(source)
    dense = {"gate": source.float(), "qkv": source}
    assert cache.materialize_dense(dense) is dense
    assert cache.materialize_dense(dense) is dense
    second = cache.materialize(source)
    assert hip.hipHostRegister.call_count == 3
    assert cache.registered_bytes == first.nbytes + second.nbytes
    assert cache.dense_bytes == 0
    cache.close()
    assert hip.hipHostUnregister.call_args_list == [call(first.data_ptr()), call(second.data_ptr())]


def test_dense_budget_leaves_room_for_future_experts(hip, monkeypatch):
    monkeypatch.setattr(hygon_dcu.psutil, "virtual_memory", lambda: SimpleNamespace(available=8 * 3 * mmap.PAGESIZE))
    source = torch.ones(mmap.PAGESIZE // 2, dtype=torch.bfloat16)
    cache = hygon_dcu.HygonHostCache(torch.device("cuda:0"), 2 * source.nbytes)
    dense = {"qkv": source}
    assert cache.materialize_dense(dense) is dense
    assert cache.materialize(source).data_ptr() != source.data_ptr()
    assert cache.materialize(source).data_ptr() != source.data_ptr()
    assert cache.registered_bytes == 2 * source.nbytes
    cache.close()


def test_fixed_host_reserve_is_applied_once_per_node(hip, monkeypatch):
    rank_bytes = 90 * 2**30
    remaining = 8 * mmap.PAGESIZE
    available = 8 * rank_bytes + 90 * 2**30 + remaining
    monkeypatch.setattr(hygon_dcu.psutil, "virtual_memory", lambda: SimpleNamespace(available=available))
    cache = hygon_dcu.HygonHostCache(torch.device("cuda:0"), rank_bytes, reserve_gib=90)
    dense = {"gate": torch.ones(mmap.PAGESIZE // 4)}
    cache.materialize_dense(dense)
    assert cache.dense_bytes == mmap.PAGESIZE
    assert cache.materialize_dense(dense) is dense
    cache.close()

    available -= remaining + 1
    cache = hygon_dcu.HygonHostCache(torch.device("cuda:0"), rank_bytes, reserve_gib=90)
    source = torch.ones(mmap.PAGESIZE // 2, dtype=torch.bfloat16)
    assert cache.materialize(source) is source
    assert cache.materialize_dense(dense) is dense
    cache.close()


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_host_reserve(value):
    with pytest.raises(ValueError, match="magi2_hygon_pin_reserve_gib"):
        hygon_dcu.HygonHostCache(torch.device("cuda:0"), 0, reserve_gib=value)


def test_partial_registration_and_cleanup_retry(hip):
    hip.hipHostRegister.side_effect = [0, 2]
    hip.hipHostUnregister.side_effect = [1, 0]
    source = torch.ones(mmap.PAGESIZE // 2, dtype=torch.bfloat16)
    cache = hygon_dcu.HygonHostCache(torch.device("cuda:0"), 3 * source.nbytes)
    first = cache.materialize(source)
    assert cache.materialize(source) is source
    assert cache.materialize(source) is source
    assert hip.hipHostRegister.call_count == 2
    cache.close()
    assert cache.registered_bytes == first.nbytes
    cache.close()
    assert hip.hipHostUnregister.call_args_list == [call(first.data_ptr())] * 2
    assert hip.hipGetLastError.call_count == 2
    assert cache.registered_bytes == 0


def test_budget_counts_all_local_workers(hip):
    cache = hygon_dcu.HygonHostCache(torch.device("cuda:0"), 128 * 2**30)
    source = torch.ones(mmap.PAGESIZE // 2, dtype=torch.bfloat16)
    assert cache.materialize(source) is source
    cache.close()
    assert not hip.mock_calls
