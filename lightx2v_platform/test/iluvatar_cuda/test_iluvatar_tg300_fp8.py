"""Offline coverage for the Iluvatar TG300 FP8 integration."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import lightx2v_platform.base.iluvatar_cuda as iluvatar_base
import lightx2v_platform.ops.attn.iluvatar_cuda.flash_attn as iluvatar_attn
import lightx2v_platform.ops.mm.iluvatar_cuda.fp8 as iluvatar_fp8
import lightx2v_platform.ops.norm.iluvatar_cuda.iluvatar_rms_norm as iluvatar_rms
from lightx2v_platform.base import get_iluvatar_arch
from lightx2v_platform.ops.attn.iluvatar_cuda.flash_attn import IluvatarFlashAttnWeight
from lightx2v_platform.ops.mm.iluvatar_cuda.fp8 import fp8_linear_iluvatar
from lightx2v_platform.ops.mm.iluvatar_cuda.q_linear import IluvatarQuantLinearFp8
from lightx2v_platform.ops.moe.iluvatar_cuda.iluvatar_moe import IluvatarFusedMoE
from lightx2v_platform.ops.norm.iluvatar_cuda.iluvatar_layer_norm import IluvatarLayerNormWeight
from lightx2v_platform.ops.norm.iluvatar_cuda.iluvatar_rms_norm import IluvatarRmsNormWeight
from lightx2v_platform.ops.rope.iluvatar_cuda.wan_rope import IluvatarWanRope

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _clear_arch_cache():
    get_iluvatar_arch.cache_clear()
    yield
    get_iluvatar_arch.cache_clear()


def _load_fused_qkv_storage():
    # Import the file directly so the independent test does not require the
    # optional gguf package pulled in by lightx2v.models...weights.__init__.
    path = REPO_ROOT / "lightx2v/models/networks/minimax_h3/weights/fused_qkv.py"
    spec = importlib.util.spec_from_file_location("_test_iluvatar_fused_qkv", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FusedQKVStorage


# ---------------------------------------------------------------------------
# Architecture selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["ivcore30", "ivcore11"])
def test_get_iluvatar_arch_uses_ixformer_arch(monkeypatch, arch):
    monkeypatch.setitem(sys.modules, "ixformer", SimpleNamespace(cuda=SimpleNamespace(cuda_arch=arch)))
    assert get_iluvatar_arch() == arch


@pytest.mark.parametrize(
    ("device_name", "expected"),
    [
        ("Iluvatar TG-V300", "ivcore30"),
        ("Iluvatar TG300", "ivcore30"),
        ("Iluvatar BI-V150", "ivcore11"),
    ],
)
def test_get_iluvatar_arch_falls_back_to_device_name(monkeypatch, device_name, expected):
    monkeypatch.setitem(sys.modules, "ixformer", SimpleNamespace(cuda=SimpleNamespace()))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _index: device_name)
    assert get_iluvatar_arch() == expected


def test_get_iluvatar_arch_returns_none_when_unknown(monkeypatch):
    monkeypatch.setitem(sys.modules, "ixformer", SimpleNamespace(cuda=SimpleNamespace()))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert get_iluvatar_arch() is None
    assert iluvatar_base.IluvatarDevice.get_arch() is None


# ---------------------------------------------------------------------------
# RMSNorm fallback
# ---------------------------------------------------------------------------


def _rms_norm_reference(x, weight, eps):
    x_float = x.float()
    output = x_float * torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        output = output * weight.float()
    return output.to(x.dtype)


def test_rms_norm_cpu_fallback_with_pin_weight_without_ixformer(monkeypatch):
    monkeypatch.setattr(iluvatar_rms, "ixf", None)
    norm = IluvatarRmsNormWeight("layers.0.norm.weight", eps=1e-5)
    weight = torch.randn(16, dtype=torch.float32)
    norm.pin_weight = weight
    x = torch.randn(2, 3, 16, dtype=torch.bfloat16)

    output = norm.apply(x)

    assert output.shape == x.shape
    assert output.dtype == x.dtype
    torch.testing.assert_close(output, _rms_norm_reference(x, weight, 1e-5))


def test_rms_norm_cpu_fallback_without_weight(monkeypatch):
    monkeypatch.setattr(iluvatar_rms, "ixf", None)
    norm = IluvatarRmsNormWeight(weight_name=None, eps=1e-6)
    x = torch.randn(4, 8, dtype=torch.float32)
    output = norm.apply(x)
    torch.testing.assert_close(output, _rms_norm_reference(x, None, 1e-6))


# ---------------------------------------------------------------------------
# Flash attention
# ---------------------------------------------------------------------------


def _install_flash_attn_mock(monkeypatch, *, lse=None, output_shape=None):
    calls = []

    def fake_flash_attn_varlen_func(**kwargs):
        calls.append(kwargs)
        q = kwargs["q"]
        output = q.clone() if output_shape is None else torch.empty(output_shape, dtype=q.dtype, device=q.device)
        if kwargs.get("return_softmax_lse", False):
            if lse is None:
                lse_tensor = torch.zeros((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device)
            else:
                lse_tensor = lse
            return output, lse_tensor
        return output

    monkeypatch.setattr(iluvatar_attn, "flash_attn_varlen_func", fake_flash_attn_varlen_func)
    return calls


def test_iluvatar_flash_attn_3d_varlen_gqa(monkeypatch):
    calls = _install_flash_attn_mock(monkeypatch)
    attention = IluvatarFlashAttnWeight()
    q = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(5, 2, 8, dtype=torch.bfloat16)
    v = torch.randn(5, 2, 8, dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)

    output = attention.apply(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=3,
        max_seqlen_kv=3,
        causal=True,
        softmax_scale=0.125,
        backend="ixattn",
    )

    assert output.shape == (5, 32)
    assert output.dtype == torch.bfloat16
    assert len(calls) == 1
    call = calls[0]
    assert call["cu_seqlens_q"].tolist() == [0, 2, 5]
    assert call["cu_seqlens_k"].tolist() == [0, 2, 5]
    assert "cu_seqlens_kv" not in call
    assert call["max_seqlen_q"] == 3
    assert call["max_seqlen_k"] == 3
    assert call["causal"] is True
    assert call["softmax_scale"] == 0.125
    assert call["backend"] == "ixattn"
    assert call["return_softmax_lse"] is False
    assert call["q"].is_contiguous() and call["k"].is_contiguous() and call["v"].is_contiguous()


def test_iluvatar_flash_attn_4d_dense_infers_varlen_metadata(monkeypatch):
    calls = _install_flash_attn_mock(monkeypatch)
    attention = IluvatarFlashAttnWeight()
    q = torch.randn(2, 3, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(2, 3, 2, 8, dtype=torch.bfloat16)
    v = torch.randn(2, 3, 2, 8, dtype=torch.bfloat16)

    output = attention.apply(q, k, v)

    assert output.shape == (6, 32)
    call = calls[0]
    assert call["cu_seqlens_q"].tolist() == [0, 3, 6]
    assert call["cu_seqlens_k"].tolist() == [0, 3, 6]
    assert call["max_seqlen_q"] == 3
    assert call["max_seqlen_k"] == 3
    assert call["causal"] is False
    assert call["softmax_scale"] is None


def test_iluvatar_flash_attn_apply_with_lse_converts_base2_to_natural(monkeypatch):
    q = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    v = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    lse_base2 = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    calls = _install_flash_attn_mock(monkeypatch, lse=lse_base2)
    attention = IluvatarFlashAttnWeight()

    output, lse = attention.apply_with_lse(q, k, v, softmax_scale=0.25, causal=True, backend="ixinfer")

    assert output.shape == (5, 32)
    assert lse.shape == (5, 4)
    assert lse.dtype == torch.float32
    torch.testing.assert_close(lse, lse_base2.transpose(0, 1) * math.log(2))
    call = calls[0]
    assert call["return_softmax_lse"] is True
    assert call["softmax_scale"] == 0.25
    assert call["causal"] is True
    assert call["backend"] == "ixinfer"


def test_iluvatar_flash_attn_empty_q_returns_empty_without_kernel(monkeypatch):
    calls = _install_flash_attn_mock(monkeypatch)
    attention = IluvatarFlashAttnWeight()
    q = torch.empty(0, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(5, 2, 8, dtype=torch.bfloat16)
    v = torch.randn(5, 2, 8, dtype=torch.bfloat16)

    output = attention.apply(q, k, v)
    output_lse, lse = attention.apply_with_lse(q, k, v)

    assert output.shape == (0, 32)
    assert output_lse.shape == (0, 32)
    assert lse.shape == (0, 4)
    assert calls == []


@pytest.mark.parametrize(
    ("cu_seqlens", "dtype", "error", "match"),
    [
        (torch.tensor([0.0, 2.0, 5.0]), torch.float32, TypeError, "integer dtype"),
        (torch.tensor([1, 2, 5], dtype=torch.int32), torch.int32, ValueError, "must be 0"),
        (torch.tensor([0, 4, 3, 5], dtype=torch.int32), torch.int32, ValueError, "monotonically"),
        (torch.tensor([0, 2, 4], dtype=torch.int32), torch.int32, ValueError, "number of tokens"),
        (torch.tensor([0, 6], dtype=torch.int32), torch.int32, ValueError, "number of tokens"),
        (torch.tensor([0], dtype=torch.int32), torch.int32, ValueError, "at least two entries"),
    ],
)
def test_iluvatar_flash_attn_rejects_invalid_cu_seqlens(monkeypatch, cu_seqlens, dtype, error, match):
    _install_flash_attn_mock(monkeypatch)
    attention = IluvatarFlashAttnWeight()
    q = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(5, 2, 8, dtype=torch.bfloat16)
    v = torch.randn(5, 2, 8, dtype=torch.bfloat16)
    cu_seqlens = cu_seqlens.to(dtype=dtype)

    with pytest.raises(error, match=match):
        attention.apply(q, k, v, cu_seqlens_q=cu_seqlens)


def test_iluvatar_flash_attn_rejects_small_max_seqlen_and_mismatched_batches(monkeypatch):
    _install_flash_attn_mock(monkeypatch)
    attention = IluvatarFlashAttnWeight()
    q = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    v = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)

    with pytest.raises(ValueError, match="smaller than the actual maximum"):
        attention.apply(q, k, v, cu_seqlens_q=cu_seqlens, cu_seqlens_kv=cu_seqlens, max_seqlen_q=2)

    with pytest.raises(ValueError, match="same number of entries"):
        attention.apply(q, k, v, cu_seqlens_q=torch.tensor([0, 5], dtype=torch.int32), cu_seqlens_kv=cu_seqlens)


def test_iluvatar_flash_attn_rejects_invalid_output_shape(monkeypatch):
    _install_flash_attn_mock(monkeypatch, output_shape=(1, 2, 3))
    attention = IluvatarFlashAttnWeight()
    q = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(5, 4, 8, dtype=torch.bfloat16)
    v = torch.randn(5, 4, 8, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="Unexpected attention output shape"):
        attention.apply(q, k, v)


# ---------------------------------------------------------------------------
# FP8 linear and quantized module
# ---------------------------------------------------------------------------


def _fp8_tensor(shape, generator):
    return torch.randn(shape, generator=generator).to(torch.float8_e4m3fn)


def test_fp8_linear_cpu_fallback_matches_dequantized_linear(monkeypatch):
    monkeypatch.setattr(iluvatar_fp8, "_can_use_ixformer_fp8", lambda *_: False)
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 64, generator=generator).to(torch.bfloat16)
    weight = _fp8_tensor((5, 64), generator)
    scale = torch.rand(5, 1, generator=generator, dtype=torch.float32) * 0.25 + 0.01
    bias = torch.randn(5, generator=generator).to(torch.bfloat16)

    output = fp8_linear_iluvatar(x, weight, scale, bias=bias, out_dtype=torch.bfloat16)

    expected = F.linear(x.float(), weight.float() * scale.reshape(-1, 1), bias.float()).to(torch.bfloat16)
    assert output.shape == (2, 3, 5)
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("scale_shape", [(5,), (5, 1)])
def test_fp8_linear_uses_ixformer_fp8_functions(monkeypatch, scale_shape):
    calls = {}

    class FakeIxFormer:
        def fp8_per_token_dynamic_scaled(self, x):
            calls["quant_input"] = x
            x_q = torch.zeros(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
            x_scale = torch.ones(x.shape[:-1], dtype=torch.float32, device=x.device)
            return x_q, x_scale

        def fp8_per_channel_mm(self, a, b, a_scale, b_scale, *, bias=None, **kwargs):
            calls["gemm"] = (a, b, a_scale, b_scale, bias, kwargs)
            return torch.ones((a.shape[0], b.shape[0]), dtype=torch.bfloat16, device=a.device)

    monkeypatch.setattr(iluvatar_fp8, "_can_use_ixformer_fp8", lambda *_: True)
    monkeypatch.setattr(iluvatar_fp8, "_get_ixformer_functions", lambda: FakeIxFormer())

    x = torch.randn(2, 3, 64, dtype=torch.bfloat16)
    weight = torch.zeros(5, 64, dtype=torch.float8_e4m3fn)
    scale = torch.ones(scale_shape, dtype=torch.float32)
    bias = torch.ones(5, dtype=torch.float32)

    output = fp8_linear_iluvatar(x, weight, scale, bias=bias, out_dtype=torch.float16)

    assert output.shape == (2, 3, 5)
    assert output.dtype == torch.float16
    assert calls["quant_input"].shape == (6, 64)
    assert calls["quant_input"].is_contiguous()
    a, b, a_scale, b_scale, kernel_bias, kwargs = calls["gemm"]
    assert a.shape == (6, 64) and a.dtype == torch.float8_e4m3fn
    assert b.shape == (5, 64) and b.dtype == torch.float8_e4m3fn and b.is_contiguous()
    assert a_scale.shape == (6,) and a_scale.dtype == torch.float32
    assert b_scale.shape == (5,) and b_scale.dtype == torch.float32 and b_scale.is_contiguous()
    assert kernel_bias.shape == (5,) and kernel_bias.dtype == torch.bfloat16
    assert kwargs == {}


def test_fp8_linear_validates_shapes_and_dtypes():
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    weight = torch.zeros(5, 64, dtype=torch.float8_e4m3fn)
    scale = torch.ones(5, 1, dtype=torch.float32)

    with pytest.raises(TypeError, match="float8_e4m3fn"):
        fp8_linear_iluvatar(x, weight.float(), scale)
    with pytest.raises(ValueError, match="one value per output channel"):
        fp8_linear_iluvatar(x, weight, torch.ones(4, 1))
    with pytest.raises(ValueError, match="input feature dimension"):
        fp8_linear_iluvatar(torch.randn(2, 32, dtype=torch.bfloat16), weight, scale)
    with pytest.raises(ValueError, match="bias must have shape"):
        fp8_linear_iluvatar(x, weight, scale, bias=torch.ones(4))


def test_fp8_linear_empty_input_returns_empty_without_kernel(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("kernel should not be called for empty inputs")

    monkeypatch.setattr(iluvatar_fp8, "_get_ixformer_functions", _fail)
    x = torch.empty(0, 64, dtype=torch.bfloat16)
    weight = torch.zeros(5, 64, dtype=torch.float8_e4m3fn)
    scale = torch.ones(5, 1, dtype=torch.float32)

    output = fp8_linear_iluvatar(x, weight, scale, out_dtype=torch.float16)
    assert output.shape == (0, 5)
    assert output.dtype == torch.float16
    assert output.device == x.device


def test_iluvatar_quant_linear_fp8_preserves_weight_and_scale_dtypes(monkeypatch):
    layer = IluvatarQuantLinearFp8(64, 8, bias=True, dtype=torch.float16)
    layer.weight = torch.randn(8, 64).to(torch.float8_e4m3fn)
    layer.weight_scale = torch.rand(8, 1, dtype=torch.float32)
    layer.bias = torch.randn(8, dtype=torch.float16)

    layer.to(dtype=torch.bfloat16)

    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight_scale.dtype == torch.float32
    assert layer.bias.dtype == torch.bfloat16

    layer.to("meta")
    assert layer.weight.device.type == "meta" and layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight_scale.device.type == "meta" and layer.weight_scale.dtype == torch.float32
    assert layer.bias.device.type == "meta" and layer.bias.dtype == torch.bfloat16


def test_iluvatar_quant_linear_fp8_forward_cpu_fallback(monkeypatch):
    monkeypatch.setattr(iluvatar_fp8, "_can_use_ixformer_fp8", lambda *_: False)
    layer = IluvatarQuantLinearFp8(64, 8, bias=False, dtype=torch.float16)
    layer.weight = torch.randn(8, 64).to(torch.float8_e4m3fn)
    layer.weight_scale = torch.rand(8, 1, dtype=torch.float32)
    x = torch.randn(2, 64, dtype=torch.bfloat16)

    output = layer(x)
    expected = fp8_linear_iluvatar(x, layer.weight, layer.weight_scale, out_dtype=torch.bfloat16)

    assert output.shape == (2, 8)
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, expected)


# ---------------------------------------------------------------------------
# Fused FP8 QKV layout
# ---------------------------------------------------------------------------


def test_fused_qkv_storage_keeps_fp8_weights_and_fp32_scales_shared():
    FusedQKVStorage = _load_fused_qkv_storage()
    generator = torch.Generator().manual_seed(1)
    sources = [IluvatarQuantLinearFp8(64, 8, bias=False, dtype=torch.bfloat16) for _ in range(3)]
    expected_weights = [_fp8_tensor((8, 64), generator) for _ in range(3)]
    expected_scales = [torch.rand(8, 1, generator=generator, dtype=torch.float32) for _ in range(3)]
    for source, weight, scale in zip(sources, expected_weights, expected_scales):
        source.weight = weight
        source.weight_scale = scale
    target = IluvatarQuantLinearFp8(64, 24, bias=False, dtype=torch.bfloat16)

    storage = FusedQKVStorage(tuple(sources), target)
    storage.refresh()

    assert target.weight.shape == (24, 64)
    assert target.weight.dtype == torch.float8_e4m3fn
    assert target.weight_scale.shape == (24, 1)
    assert target.weight_scale.dtype == torch.float32
    assert target.bias is None

    target_weight_ptr = target.weight.untyped_storage().data_ptr()
    target_scale_ptr = target.weight_scale.untyped_storage().data_ptr()
    for offset, (source, weight, scale) in enumerate(zip(sources, expected_weights, expected_scales)):
        assert source.weight.untyped_storage().data_ptr() == target_weight_ptr
        assert source.weight.storage_offset() == offset * 8 * 64
        assert source.weight.dtype == torch.float8_e4m3fn
        assert torch.equal(source.weight.float(), weight.float())
        assert source.weight_scale.untyped_storage().data_ptr() == target_scale_ptr
        assert source.weight_scale.storage_offset() == offset * 8
        assert source.weight_scale.dtype == torch.float32
        assert torch.equal(source.weight_scale, scale)

    torch.testing.assert_close(target.weight_scale, torch.cat(expected_scales, dim=0))


# ---------------------------------------------------------------------------
# RoPE fallback and H3 partial rotary contract
# ---------------------------------------------------------------------------


def _manual_rope(x, cos, sin, rotary_dim, layout):
    """Reference RoPE for [seq, dim] or [seq, heads, dim] inputs."""
    x_float = x.float()
    x_rot = x_float[..., :rotary_dim]
    x_pass = x_float[..., rotary_dim:]
    cos = cos[: x.shape[0]].float()
    sin = sin[: x.shape[0]].float()
    if x.ndim == 3:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    if layout == "interleaved":
        first, second = x_rot[..., 0::2], x_rot[..., 1::2]
        output = torch.empty_like(x_rot)
        output[..., 0::2] = first * cos - second * sin
        output[..., 1::2] = first * sin + second * cos
    else:
        first, second = x_rot.chunk(2, dim=-1)
        output = torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
    output = output.to(x.dtype)
    return torch.cat((output, x_pass.to(x.dtype)), dim=-1) if x_pass.shape[-1] else output


def _rope_full_cache(kind, layout, cos, sin):
    if kind == "complex":
        return torch.complex(cos, sin)
    if kind == "tuple_half":
        return cos, sin
    if layout == "interleaved":
        return cos.repeat_interleave(2, dim=-1), sin.repeat_interleave(2, dim=-1)
    return torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)


def test_iluvatar_wan_rope_matches_reference_across_layouts_caches_and_ranks():
    generator = torch.Generator().manual_seed(2)
    seqlen, head_dim, rotary_dim, heads = 7, 24, 16, 3
    angles = torch.randn(seqlen, rotary_dim // 2, generator=generator)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    for layout in ("interleaved", "split_half"):
        rope = IluvatarWanRope(layout=layout)
        for kind in ("complex", "tuple_half", "tuple_full"):
            cache = _rope_full_cache(kind, layout, cos, sin)

            x2d = torch.randn(seqlen, head_dim, generator=generator, dtype=torch.float32)
            out2d = rope.apply_single(x2d, cache, rotary_dim=rotary_dim)
            ref2d = _manual_rope(x2d, cos, sin, rotary_dim, layout)
            torch.testing.assert_close(out2d, ref2d, atol=1e-6, rtol=1e-6)
            assert torch.equal(out2d[..., rotary_dim:], x2d[..., rotary_dim:])

            x3d = torch.randn(seqlen, heads, head_dim, generator=generator).to(torch.bfloat16)
            out3d = rope.apply_single(x3d, cache, rotary_dim=rotary_dim)
            ref3d = _manual_rope(x3d, cos, sin, rotary_dim, layout)
            torch.testing.assert_close(out3d, ref3d, atol=2e-2, rtol=2e-2)
            assert torch.equal(out3d[..., rotary_dim:], x3d[..., rotary_dim:])

            x4d = torch.randn(2, seqlen, heads, head_dim, generator=generator).to(torch.bfloat16)
            out4d = rope.apply_single(x4d, cache, rotary_dim=rotary_dim)
            ref4d = torch.stack([_manual_rope(x4d[b], cos, sin, rotary_dim, layout) for b in range(2)], dim=0)
            torch.testing.assert_close(out4d, ref4d, atol=2e-2, rtol=2e-2)
            assert torch.equal(out4d[..., rotary_dim:], x4d[..., rotary_dim:])


def test_iluvatar_wan_rope_positions_and_different_qk_lengths():
    generator = torch.Generator().manual_seed(3)
    seqlen, head_dim, rotary_dim = 8, 32, 16
    angles = torch.randn(seqlen, rotary_dim // 2, generator=generator)
    cos, sin = torch.cos(angles), torch.sin(angles)
    cache = torch.complex(cos, sin)
    rope = IluvatarWanRope(layout="split_half")

    q = torch.randn(5, 4, head_dim, generator=generator).to(torch.bfloat16)
    k = torch.randn(5, 2, head_dim, generator=generator).to(torch.bfloat16)
    positions = torch.tensor([7, 0, 5, 2, 3], dtype=torch.long)
    q_out, k_out = rope.apply(q, k, cache, positions=positions, rotary_dim=rotary_dim)
    selected_cos = cos.index_select(0, positions)
    selected_sin = sin.index_select(0, positions)
    torch.testing.assert_close(q_out, _manual_rope(q, selected_cos, selected_sin, rotary_dim, "split_half"), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_out, _manual_rope(k, selected_cos, selected_sin, rotary_dim, "split_half"), atol=2e-2, rtol=2e-2)

    k_long = torch.randn(seqlen, 2, head_dim, generator=generator).to(torch.bfloat16)
    q_out, k_out = rope.apply(q, k_long, cache, rotary_dim=rotary_dim)
    torch.testing.assert_close(q_out, _manual_rope(q, cos, sin, rotary_dim, "split_half"), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_out, _manual_rope(k_long, cos, sin, rotary_dim, "split_half"), atol=2e-2, rtol=2e-2)


def test_iluvatar_wan_rope_h3_partial_96_of_128_split_half_contract():
    generator = torch.Generator().manual_seed(4)
    seqlen, head_dim, rotary_dim = 6, 128, 96
    x = torch.randn(seqlen, 2, head_dim, generator=generator).to(torch.bfloat16)
    angles = torch.randn(seqlen, rotary_dim // 2, generator=generator)
    cos_half, sin_half = torch.cos(angles), torch.sin(angles)
    # MiniMax-H3 builds [freqs, freqs] before cos/sin.  The split-half kernel
    # must take the first half of that duplicated full-width cache.
    cos_h3 = torch.cat((cos_half, cos_half), dim=-1)
    sin_h3 = torch.cat((sin_half, sin_half), dim=-1)

    output = IluvatarWanRope(layout="split_half").apply_single(x, (cos_h3, sin_h3), rotary_dim=rotary_dim)

    expected = _manual_rope(x, cos_half, sin_half, rotary_dim, "split_half")
    torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)
    assert torch.equal(output[..., rotary_dim:], x[..., rotary_dim:])


def test_iluvatar_wan_rope_rejects_invalid_inputs():
    rope = IluvatarWanRope(layout="interleaved")
    x = torch.randn(5, 2, 16)
    cache = torch.complex(torch.ones(5, 8), torch.zeros(5, 8))

    with pytest.raises(ValueError, match="even"):
        rope.apply_single(x, cache, rotary_dim=15)
    with pytest.raises(ValueError, match="expected at least"):
        rope.apply_single(torch.randn(6, 2, 16), cache, rotary_dim=16)
    with pytest.raises(ValueError, match="entries"):
        rope.apply_single(x, cache, positions=[0, 1], rotary_dim=16)
    with pytest.raises(TypeError, match="cos_sin_cache"):
        rope.apply_single(x, torch.ones(5, 16), rotary_dim=16)
    with pytest.raises(ValueError, match="2D \\[seq, dim\\]"):
        rope.apply_single(torch.randn(16), cache, rotary_dim=16)


# ---------------------------------------------------------------------------
# Recipe and launch script checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("task", "num_frames"),
    [("refa2v", 974), ("refa2av", 957)],
)
def test_iluvatar_realita_fp8_recipe_and_script(task, num_frames):
    config_path = REPO_ROOT / f"configs/platforms/iluvatar_cuda/sensenova_realita_v1_{task}_fp8_sp4.json"
    script_path = REPO_ROOT / f"scripts/platforms/iluvatar_cuda/run_sensenova_realita_v1_{task}_fp8_sp4.sh"
    config = json.loads(config_path.read_text())
    script = script_path.read_text()

    assert config["dit_quant_scheme"] == "fp8-iluvatar"
    assert config["text_encoder_quant_scheme"] == "fp8-iluvatar"
    assert config["video_vae_quant_scheme"] == "fp8-iluvatar"
    assert config["attn_type"] == "iluvatar_flash_attn"
    assert config["qwen3vl_attn_type"] == "iluvatar_flash_attn"
    assert config["rms_type"] == "torch_native"
    assert config["rope_type"] == "iluvatar_wan_rope"
    assert config["parallel"]["seq_p_size"] == 4
    assert config["request_defaults"]["num_frames"] == num_frames
    assert config["request_defaults"]["size"] == [1344, 768]
    assert "CUDA_VISIBLE_DEVICES:-0,1,2,3" in script
    assert "--nproc_per_node=4" in script
    assert f"--task {task}" in script
    assert str(num_frames) in script


# ---------------------------------------------------------------------------
# Parallel env & architecture guard
# ---------------------------------------------------------------------------


def test_init_parallel_env_uses_local_rank_and_skips_reinit(monkeypatch):
    events = []
    monkeypatch.setenv("RANK", "5")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(iluvatar_base.torch.cuda, "set_device", lambda idx: events.append(("set_device", idx)))
    monkeypatch.setattr(iluvatar_base.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(iluvatar_base.dist, "init_process_group", lambda **kwargs: events.append(("init_pg", kwargs["backend"])))

    iluvatar_base.IluvatarDevice.init_parallel_env()
    assert events == [("set_device", 1), ("init_pg", "nccl")]

    events.clear()
    monkeypatch.setattr(iluvatar_base.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(iluvatar_base.dist, "get_rank", lambda: 5)
    iluvatar_base.IluvatarDevice.init_parallel_env()
    assert events == [("set_device", 1)]


def test_can_use_ixformer_fp8_blocks_bi150_arch(monkeypatch):
    x = torch.empty((2, 64), dtype=torch.bfloat16, device="meta")
    w = torch.empty((16, 64), dtype=torch.float8_e4m3fn, device="meta")

    monkeypatch.setattr(iluvatar_fp8, "get_iluvatar_arch", lambda: iluvatar_base.ILUVATAR_ARCH_BI150)
    assert iluvatar_fp8._can_use_ixformer_fp8(x, w) is False


# ---------------------------------------------------------------------------
# Real GPU numerical checks (skipped on CPU-only hosts)
# ---------------------------------------------------------------------------


def _requires_cuda_tg300():
    return not (torch.cuda.is_available() and get_iluvatar_arch() == iluvatar_base.ILUVATAR_ARCH_TG300)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/Iluvatar GPU")
def test_gpu_iluvatar_flash_attn_skips_cpu_validation_with_explicit_max_seqlen(monkeypatch):
    calls = _install_flash_attn_mock(monkeypatch)

    def _fail_validate(*args, **kwargs):
        raise AssertionError("_validate_cu_seqlens should not run when GPU cu_seqlens and max_seqlen are both provided")

    monkeypatch.setattr(iluvatar_attn, "_validate_cu_seqlens", _fail_validate)
    attention = IluvatarFlashAttnWeight()
    q = torch.randn(5, 4, 8, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(5, 2, 8, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(5, 2, 8, dtype=torch.bfloat16, device="cuda")
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")

    out = attention.apply(q, k, v, cu_seqlens_q=cu_seqlens, cu_seqlens_kv=cu_seqlens, max_seqlen_q=3, max_seqlen_kv=3)
    assert out.shape == (5, 32)
    assert len(calls) == 1


@pytest.mark.skipif(_requires_cuda_tg300(), reason="requires Iluvatar TG300 GPU")
@pytest.mark.parametrize("with_bias", [False, True])
def test_gpu_fp8_linear_iluvatar_matches_dequantized_reference(with_bias):
    torch.manual_seed(0)
    x = torch.randn(2, 16, 128, dtype=torch.bfloat16, device="cuda") * 0.5
    w_fp32 = torch.randn(64, 128, dtype=torch.float32, device="cuda") * 0.5
    w_scale = (w_fp32.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-6)
    w_fp8 = (w_fp32 / w_scale).to(torch.float8_e4m3fn)
    bias = torch.randn(64, dtype=torch.bfloat16, device="cuda") * 0.1 if with_bias else None

    out = fp8_linear_iluvatar(x, w_fp8, w_scale, bias=bias, out_dtype=torch.bfloat16)

    # Compare against the quantized-activation FP32 reference to verify exact
    # scale/layout/bias semantics without E4M3 activation-quantization noise.
    ixf_funcs = iluvatar_fp8._get_ixformer_functions()
    x_q, x_scale = ixf_funcs.fp8_per_token_dynamic_scaled(x.reshape(-1, 128).contiguous())
    x_dequant = (x_q.float() * x_scale.float().unsqueeze(-1)).reshape_as(x)
    ref_quant = F.linear(
        x_dequant,
        w_fp8.float() * w_scale.float(),
        bias.float() if bias is not None else None,
    ).to(torch.bfloat16)
    ref_unquant = F.linear(
        x.float(),
        w_fp8.float() * w_scale.float(),
        bias.float() if bias is not None else None,
    )

    assert out.shape == (2, 16, 64)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, ref_quant, rtol=2e-2, atol=2e-2)
    cos_sim = F.cosine_similarity(out.float().reshape(-1), ref_unquant.reshape(-1), dim=0)
    assert cos_sim.item() > 0.995


@pytest.mark.skipif(_requires_cuda_tg300(), reason="requires Iluvatar TG300 GPU")
@pytest.mark.parametrize("causal", [False, True])
def test_gpu_iluvatar_flash_attn_matches_sdpa_and_lse(causal):
    torch.manual_seed(0)
    seq_len, q_heads, kv_heads, head_dim = 32, 8, 2, 128
    q = torch.randn(seq_len, q_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.25
    k = torch.randn(seq_len, kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.25
    v = torch.randn(seq_len, kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") * 0.25
    scale = head_dim**-0.5

    attention = IluvatarFlashAttnWeight()
    out = attention.apply(q, k, v, causal=causal, softmax_scale=scale)
    out_lse, lse = attention.apply_with_lse(q, k, v, causal=causal, softmax_scale=scale)

    repeat = q_heads // kv_heads
    k_rep = k.repeat_interleave(repeat, dim=1)
    v_rep = v.repeat_interleave(repeat, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k_rep.float()) * scale
    if causal:
        mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device="cuda"), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    ref_lse = torch.logsumexp(scores, dim=-1).transpose(0, 1)
    probs = torch.softmax(scores, dim=-1)
    ref_out = torch.einsum("hqk,khd->qhd", probs, v_rep.float()).reshape(seq_len, q_heads * head_dim).to(torch.bfloat16)

    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out_lse, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(lse, ref_lse, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(_requires_cuda_tg300(), reason="requires Iluvatar TG300 GPU")
@pytest.mark.parametrize(("layout", "rotary_dim"), [("split_half", 96), ("interleaved", 128)])
def test_gpu_iluvatar_wan_rope_triton_matches_torch_reference(layout, rotary_dim):
    torch.manual_seed(0)
    seq_len, heads, head_dim = 24, 4, 128
    xq = torch.randn(seq_len, heads, head_dim, dtype=torch.bfloat16, device="cuda")
    xk = torch.randn(seq_len, heads, head_dim, dtype=torch.bfloat16, device="cuda")
    angles = torch.randn(seq_len, rotary_dim // 2, dtype=torch.float32, device="cuda")
    cos, sin = torch.cos(angles), torch.sin(angles)

    rope = IluvatarWanRope(layout=layout)
    out_q, out_k = rope.apply(xq, xk, (cos, sin), rotary_dim=rotary_dim)
    ref_q, ref_k = rope.apply(xq.cpu(), xk.cpu(), (cos.cpu(), sin.cpu()), rotary_dim=rotary_dim)

    torch.testing.assert_close(out_q.cpu(), ref_q, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_k.cpu(), ref_k, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(_requires_cuda_tg300(), reason="requires Iluvatar TG300 GPU")
def test_gpu_iluvatar_rms_norm_matches_torch_reference():
    torch.manual_seed(0)
    x = torch.randn(8, 128, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(128, dtype=torch.bfloat16, device="cuda")
    norm = IluvatarRmsNormWeight("norm.weight", eps=1e-5)
    norm.weight = weight

    out = norm.apply(x)
    ref = iluvatar_rms._torch_rms_norm(x, weight, 1e-5)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


def test_iluvatar_layer_norm_cpu_fallback_with_and_without_affine():
    x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    norm_affine = IluvatarLayerNormWeight("ln.weight", "ln.bias", eps=1e-5)
    norm_affine.pin_weight = torch.randn(32, dtype=torch.float32)
    norm_affine.pin_bias = torch.randn(32, dtype=torch.float32)

    out_affine = norm_affine.apply(x)
    ref_affine = F.layer_norm(x, (32,), norm_affine.pin_weight.to(x.dtype), norm_affine.pin_bias.to(x.dtype), 1e-5)
    torch.testing.assert_close(out_affine, ref_affine)

    norm_plain = IluvatarLayerNormWeight(None, None, eps=1e-5)
    out_plain = norm_plain.apply(x)
    torch.testing.assert_close(out_plain, F.layer_norm(x, (32,), None, None, 1e-5))


@pytest.mark.skipif(_requires_cuda_tg300(), reason="requires Iluvatar TG300 GPU")
def test_gpu_iluvatar_layer_norm_matches_torch_reference():
    torch.manual_seed(0)
    x = torch.randn(8, 128, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(128, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(128, dtype=torch.bfloat16, device="cuda")
    norm = IluvatarLayerNormWeight("ln.weight", "ln.bias", eps=1e-5)
    norm.weight = weight
    norm.bias = bias

    out = norm.apply(x)
    ref = F.layer_norm(x, (128,), weight, bias, 1e-5)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("activation", ["gelu", "swiglu"])
def test_iluvatar_fused_moe_cpu_fallback_matches_reference(activation):
    torch.manual_seed(0)
    num_experts, num_tokens, top_k, hidden, inter = 4, 6, 2, 16, 32
    fc1_out = inter if activation == "gelu" else inter * 2
    fc1_w = torch.randn(num_experts, fc1_out, hidden, dtype=torch.bfloat16) * 0.2
    fc2_w = torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16) * 0.2
    fc1_b = torch.randn(num_experts, fc1_out, dtype=torch.bfloat16) * 0.1
    fc2_b = torch.randn(num_experts, hidden, dtype=torch.bfloat16) * 0.1
    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
    experts = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [1, 2], [0, 3]], dtype=torch.int32)
    scales = torch.full((num_tokens, top_k), 0.5, dtype=torch.float32)

    moe = IluvatarFusedMoE(fc1_w, fc2_w, activation, fc1_b, fc2_b)
    out = moe.apply(x, experts, scales)

    expected = torch.zeros_like(x)
    for t in range(num_tokens):
        for s in range(top_k):
            e = int(experts[t, s])
            h = F.linear(x[t : t + 1], fc1_w[e], fc1_b[e])
            if activation == "gelu":
                h = F.gelu(h, approximate="none")
            else:
                val, gate = h.chunk(2, dim=-1)
                h = val * F.silu(gate)
            y = F.linear(h, fc2_w[e], fc2_b[e])
            expected[t] += (y.squeeze(0).float() * scales[t, s]).to(x.dtype)

    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(_requires_cuda_tg300(), reason="requires Iluvatar TG300 GPU")
@pytest.mark.parametrize("activation", ["gelu", "swiglu"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_gpu_iluvatar_fused_moe_matches_torch_reference(activation, with_bias):
    torch.manual_seed(0)
    num_experts, num_tokens, top_k, hidden, inter = 4, 12, 2, 64, 128
    fc1_out = inter if activation == "gelu" else inter * 2
    fc1_w = torch.randn(num_experts, fc1_out, hidden, dtype=torch.bfloat16, device="cuda") * 0.2
    fc2_w = torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16, device="cuda") * 0.2
    fc1_b = torch.randn(num_experts, fc1_out, dtype=torch.bfloat16, device="cuda") * 0.1 if with_bias else None
    fc2_b = torch.randn(num_experts, hidden, dtype=torch.bfloat16, device="cuda") * 0.1 if with_bias else None
    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
    experts = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32, device="cuda")
    # Ensure distinct experts per token for standard top-k routing.
    experts[:, 1] = (experts[:, 0] + 1) % num_experts
    scales = torch.softmax(torch.randn(num_tokens, top_k, dtype=torch.float32, device="cuda"), dim=-1)

    moe = IluvatarFusedMoE(fc1_w, fc2_w, activation, fc1_b, fc2_b)
    out = moe.apply(x, experts, scales)
    ref = moe._apply_torch_fallback(x, experts, scales, torch.empty_like(x))

    torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)
