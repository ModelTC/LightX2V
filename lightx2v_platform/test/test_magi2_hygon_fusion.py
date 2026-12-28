# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 interleaved expert activation checks. The final test runs on a DTK device."""

import os
from unittest.mock import MagicMock, Mock

import pytest
import torch

from lightx2v_platform.ops.moe.hygon_dcu import magi2


@pytest.fixture(autouse=True)
def reset_cache(monkeypatch):
    monkeypatch.setattr(magi2, "_FUSED_ACT_STATUS", {})
    monkeypatch.setattr(magi2, "_FUSED_COMBINE_STATUS", {})


def _reference(x):
    gate, up = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    gate = gate.clamp(max=7)
    return (gate * (gate * 1.702).sigmoid() * (up.clamp(-7, 7) + 1)).to(x.dtype)


def test_verified_once_per_width():
    x = torch.randn(2, 259, 8, dtype=torch.bfloat16)
    reference = Mock(side_effect=_reference)
    fused = Mock(side_effect=_reference)
    for batch in (x, x[:, :4], x[..., :4]):
        torch.testing.assert_close(magi2._checked_swiglu(batch, reference, fused), _reference(batch))
    assert fused.call_count == 3
    assert reference.call_count == 2
    assert all(call.args[0].shape[0] <= 128 for call in reference.call_args_list)


@pytest.mark.parametrize("failure", ["split_halves", "compile", "shape"])
def test_failed_kernel_falls_back_without_retry(failure):
    x = torch.tensor([[[9, -11, -1.5, 2]]], dtype=torch.bfloat16)

    def broken(t):
        if failure == "compile":
            raise RuntimeError("kernel compilation failed")
        if failure == "shape":
            return _reference(t).squeeze(0)
        return _reference(t[..., [0, 2, 1, 3]])

    fused = Mock(side_effect=broken)
    for _ in range(2):
        torch.testing.assert_close(magi2._checked_swiglu(x, _reference, fused), _reference(x))
    fused.assert_called_once()


def test_oom_is_not_swallowed():
    x = torch.ones(1, 1, 4, dtype=torch.bfloat16)
    with pytest.raises(torch.OutOfMemoryError):
        magi2._checked_swiglu(x, _reference, Mock(side_effect=torch.OutOfMemoryError))


def test_cpu_skips_fused_callback(monkeypatch):
    monkeypatch.setenv("MAGI2_FUSED_ACT", "1")
    x = torch.ones(2, 2, dtype=torch.bfloat16)
    w13 = torch.ones(1, 4, 2, dtype=x.dtype)
    w2 = torch.ones(1, 2, 2, dtype=x.dtype)
    fused = Mock()
    magi2.batched_experts(x, torch.zeros(2, dtype=torch.long), [2], w13, w2, _reference, fused)
    fused.assert_not_called()


@pytest.mark.parametrize("failure", [None, "compile", "wrong_result"])
@pytest.mark.parametrize("heads", [1, 2])
def test_packed_experts_in_expert_order(failure, heads):
    rng = torch.Generator().manual_seed(42)
    n, experts, dim = 171, 10, 512
    x = torch.randn(n, heads, dim, generator=rng).bfloat16()
    weights, ids = torch.randn(heads, n, experts, generator=rng).topk(8)
    w13 = torch.randn(heads * experts, 32, dim, generator=rng).bfloat16()
    w2 = torch.randn(heads * experts, dim, 16, generator=rng).bfloat16()
    expected = torch.zeros_like(x, dtype=torch.float32)
    for h in range(heads):
        for e in range(experts):
            token, slot = torch.where(ids[h] == e)
            row = h * experts + e
            hidden = _reference(x[token, h] @ w13[row].T)
            expected[token, h] += (hidden @ w2[row].T).float() * weights[h, token, slot, None]

    def combine(packed, rows, scales, out, *, D, TOP_K, enable_fp_fusion):
        if failure == "compile" and kernel.__getitem__.call_count == heads:
            raise RuntimeError("last head failed")
        out.zero_()
        for k in range(TOP_K):
            out.add_(packed[rows[:, k]].float() * scales[:, k, None])
        if failure == "wrong_result":
            out.fill_(float("nan"))

    kernel = MagicMock()
    kernel.__getitem__.return_value.side_effect = combine
    for _ in range(2):
        result = magi2.try_packed_heads(x, ids, weights, w13, w2, experts, _reference, None, kernel)
        if failure:
            assert result is None
        else:
            torch.testing.assert_close(result, expected.bfloat16(), rtol=0, atol=0)
    expected_calls = {"wrong_result": 1, "compile": heads, None: 2 * heads}
    assert kernel.__getitem__.call_count == expected_calls[failure]
    assert kernel.__getitem__.return_value.call_args.kwargs == {"D": dim, "TOP_K": 8, "enable_fp_fusion": False}


@pytest.mark.skipif(os.getenv("PLATFORM") != "hygon_dcu" or not torch.cuda.is_available(), reason="requires a Hygon DCU")
@pytest.mark.parametrize("heads", [1, 2])
def test_dtk_expert_path_uses_triton(monkeypatch, heads):
    pytest.importorskip("triton")
    from lightx2v_platform.ops.magi2.hygon_dcu import kernels

    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=device).manual_seed(42)
    experts, dim, width = 10, 512, 2048

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=rng, dtype=torch.bfloat16)

    x = rand(257, heads, dim)
    gate = rand(heads * experts, dim).float()
    bias = torch.zeros(heads * experts, device=device)
    w13 = rand(heads * experts, 2 * width, dim) * 0.08
    w2 = rand(heads * experts, dim, width) * 0.025

    def run():
        return kernels.magi2_mh_moe_ranked_op(x, gate, gate, bias, w13, w2, 8, 5.16, True, "sigmoid", heads, experts, reference_precision=True).float()

    monkeypatch.delenv("MAGI2_FUSED_COMBINE", raising=False)
    monkeypatch.setenv("MAGI2_FUSED_ACT", "0")
    ref = run()
    assert not magi2._FUSED_ACT_STATUS
    monkeypatch.setenv("MAGI2_FUSED_ACT", "1")
    result = run()
    assert magi2._FUSED_ACT_STATUS[(device, 2 * width)]
    assert (result - ref).norm() < 1e-3 * ref.norm()
    assert not magi2._FUSED_COMBINE_STATUS
    monkeypatch.setenv("MAGI2_FUSED_COMBINE", "1")
    packed = run()
    assert magi2._FUSED_COMBINE_STATUS[device]
    assert (packed - result).norm() < 1e-3 * result.norm()
