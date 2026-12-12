"""MLU attention accounting and MoE routing regressions."""

import pytest
import torch

from lightx2v.common.ops.moe.fused_moe import TorchExpertLoopFusedMoE
from lightx2v.utils.ops_profile import _active_counter, _mlu_xformers_pairs, pipeline_ops_scope

requires_mlu = pytest.mark.skipif(not hasattr(torch, "mlu") or not torch.mlu.is_available(), reason="requires MLU")


def test_xformers_dense_and_unsupported_layouts():
    q, k = torch.empty(2, 3, 4, 8), torch.empty(2, 5, 4, 8)
    assert _mlu_xformers_pairs(q, k, {"bias": torch.ones(3, 5)}) == 8 * 15
    assert _mlu_xformers_pairs(q, k, {"is_causal": True, "is_topleft": True}) == 8 * 6
    assert _mlu_xformers_pairs(q, k, {"is_causal": True, "is_topleft": False}) == 8 * 12
    for options in ({"window_left": 2}, {"window_right": 0}, {"cu_seqlens_q": torch.tensor([0, 3])}, {"seqused_k": torch.tensor([4])}):
        assert _mlu_xformers_pairs(q, k, options) is None


@requires_mlu
@pytest.mark.parametrize("preallocated", [False, True])
def test_mlu_flash_counted_once(preallocated):
    tmo = pytest.importorskip("torch_mlu_ops")
    q = torch.randn(2, 32, 4, 64, device="mlu", dtype=torch.float16)
    k = torch.randn(2, 64, 4, 64, device="mlu", dtype=q.dtype)
    out = torch.empty_like(q) if preallocated else None
    with _active_counter("mlu") as counter, pipeline_ops_scope("mlu"):
        tmo.flash_attention(q, k, k, out, None, None, None, None, 32, 64, 0.125, False, compute_dtype=q.dtype)
    per_matmul = 2 * 2 * 4 * 32 * 64 * 64
    assert counter.counts == {(kind, q.dtype, q.dtype, None): per_matmul for kind in ("attention.qk", "attention.pv")}
    assert not counter.gaps


@requires_mlu
def test_mlu_moe_route_restore():
    weights = torch.arange(8, dtype=torch.float32).view(2, 2, 2) / 8
    x = torch.eye(2)
    ids = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32)
    scales = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    expected = TorchExpertLoopFusedMoE(weights, weights, "gelu").apply(x, ids, scales)
    op = TorchExpertLoopFusedMoE(weights.mlu(), weights.mlu(), "gelu")
    actual = op.apply(x.mlu(), ids.mlu(), scales.mlu())
    torch.testing.assert_close(actual.cpu(), expected)


@requires_mlu
def test_mlu_xformers_additive_bias():
    xops = pytest.importorskip("xformers.ops")
    q = torch.randn(2, 32, 4, 64, device="mlu", dtype=torch.float16)
    k = torch.randn(2, 64, 4, 64, device="mlu", dtype=q.dtype)
    bias = torch.zeros(2, 4, 32, 64, device="mlu", dtype=q.dtype)
    with _active_counter("mlu") as counter:
        xops.memory_efficient_attention(q, k, k, attn_bias=bias)
    assert counter.counts.total() == 4 * 2 * 4 * 32 * 64 * 64
    assert not counter.gaps


@requires_mlu
@pytest.mark.parametrize("batch", [1, 2])
def test_mlu_packed_flash_device_lengths(batch):
    tmo = pytest.importorskip("torch_mlu_ops")
    q = torch.randn(batch * 32, 4, 64, device="mlu", dtype=torch.float16)
    cu = torch.arange(batch + 1, device="mlu", dtype=torch.int32) * 32
    with _active_counter("mlu") as counter:
        tmo.flash_attention(q, q, q, None, cu, cu, None, None, 32, 32, 0.125, False, compute_dtype=q.dtype)
    if batch == 1:
        assert counter.counts.total() == 4 * 4 * 32 * 32 * 64
        assert not counter.gaps
    else:
        # Avoid synchronizing the device to retrieve individual lengths.
        assert not counter.counts
        assert counter.gaps == {"torch_mlu_ops::aot_flash_attention (token pairs unavailable)": 1}


@requires_mlu
@pytest.mark.parametrize("sage,causal", [(False, False), (True, False), (True, True)])
def test_mlu_dense_bias_and_sage(sage, causal):
    pytest.importorskip("torch_mlu_ops")
    from lightx2v_platform.ops.attn.cambricon_mlu.flash_attn import MluFlashAttnWeight
    from lightx2v_platform.ops.attn.cambricon_mlu.sage_attn import MluSageAttnWeight

    q = torch.randn(1, 32, 4, 64, device="mlu", dtype=torch.bfloat16)
    k = torch.randn(1, 64, 4, 64, device="mlu", dtype=q.dtype)
    op = MluSageAttnWeight() if sage else MluFlashAttnWeight()
    options = {} if sage else {"attn_bias": torch.zeros(1, 4, 32, 64, device=q.device, dtype=q.dtype)}
    with _active_counter("mlu") as counter, pipeline_ops_scope("mlu"):
        op.apply(q, k, k, max_seqlen_q=32, max_seqlen_kv=64, causal=causal, **options)
    pairs = sum(range(33, 65)) if causal else 32 * 64
    work = 2 * 4 * pairs * 64
    dtype = torch.int8 if sage else q.dtype
    assert counter.counts == {("attention.qk", dtype, dtype, None): work, ("attention.pv", q.dtype, q.dtype, None): work}
    assert not counter.gaps


@pytest.mark.parametrize("enabled", [False, True])
def test_pipeline_gap_log_is_optional_and_local(monkeypatch, enabled):
    messages = []
    monkeypatch.setattr("lightx2v.utils.ops_profile.logger.info", messages.append)
    monkeypatch.setenv("LIGHTX2V_PROFILE_OPS_GAPS", str(int(enabled)))
    with _active_counter("cpu") as counter:
        counter.gaps["previous"] += 1
        with pipeline_ops_scope("cpu"):
            counter.gaps["current"] += 2
    assert messages.pop() == "[Pipeline] ops=0"
    assert messages == (["[Profile Ops] Uncounted: {'current': 2}"] if enabled else [])
