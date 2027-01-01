import pytest
import torch

from lightx2v.common.ops.rope.kernels import triton_rope
from lightx2v.common.ops.rope.kernels.triton_rope import (
    RopeLaunchConfig,
    apply_real_rope_triton,
    triton_rope_launch_config,
)
from lightx2v.common.ops.rope.torch_rope import TorchRealRope


def _reference_real_rope(x, cos, sin, rotary_dim, layout):
    """Explicit FP32 reference matching TorchRealRope.apply_single."""
    x_float = x[..., :rotary_dim].to(torch.float32)
    x_pass = x[..., rotary_dim:]
    head_broadcast = cos.ndim == x.ndim - 1
    if head_broadcast:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    cos = cos.to(torch.float32)
    sin = sin.to(torch.float32)
    half = rotary_dim // 2
    if layout == "split_half":
        first, second = x_float.chunk(2, dim=-1)
        if cos.shape[-1] == rotary_dim:
            cos_first, cos_second = cos[..., :half], cos[..., half:]
            sin_first, sin_second = sin[..., :half], sin[..., half:]
        else:
            cos_first = cos_second = cos
            sin_first = sin_second = sin
        output = torch.cat(
            (first * cos_first - second * sin_first, second * cos_second + first * sin_second),
            dim=-1,
        )
    else:
        first, second = x_float[..., 0::2], x_float[..., 1::2]
        if cos.shape[-1] == rotary_dim:
            cos_first, cos_second = cos[..., 0::2], cos[..., 1::2]
            sin_first, sin_second = sin[..., 0::2], sin[..., 1::2]
        else:
            cos_first = cos_second = cos
            sin_first = sin_second = sin
        output = torch.empty_like(x_float)
        output[..., 0::2] = first * cos_first - second * sin_first
        output[..., 1::2] = first * sin_second + second * cos_second
    return torch.cat((output.to(x.dtype), x_pass), dim=-1)


def test_rope_launch_config_is_shape_dependent():
    assert triton_rope_launch_config("xpu", head_dim=128, rows=15906 * 56) == RopeLaunchConfig(8, 4)
    assert triton_rope_launch_config("cuda", head_dim=64, rows=128) == RopeLaunchConfig(4, 4)
    assert triton_rope_launch_config(torch.device("xpu"), head_dim=192, rows=2048) == RopeLaunchConfig(4, 8)


def test_fused_rope_rejects_unsupported_inputs_on_cpu():
    x = torch.randn(8, 2, 64)
    cos = torch.randn(8, 64)
    sin = torch.randn(8, 64)
    assert apply_real_rope_triton(x, cos, sin, 64, "split_half") is None
    assert apply_real_rope_triton(x, cos, sin, 64, "unknown") is None
    assert apply_real_rope_triton(x, cos, sin, 64, "split_half", compute_dtype=torch.bfloat16) is None
    # Non-contiguous activations keep the generic PyTorch path.
    assert apply_real_rope_triton(x.transpose(0, 1), cos, sin, 64, "split_half") is None


def test_torch_real_rope_cpu_matches_reference():
    torch.manual_seed(0)
    x = torch.randn(16, 3, 64)
    cos = torch.randn(16, 32)
    sin = torch.randn(16, 32)
    rope = TorchRealRope(layout="split_half", compute_dtype=torch.float32)
    got = rope.apply_single(x, (cos, sin), rotary_dim=32)
    ref = _reference_real_rope(x, cos, sin, 32, "split_half")
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(
    not (triton_rope.HAS_TRITON and getattr(torch, "xpu", None) and torch.xpu.is_available()),
    reason="fused RoPE kernel requires a Triton-capable XPU",
)
@pytest.mark.parametrize(
    "shape,rotary_dim,layout,freq_mode,head_broadcast",
    [
        ((128, 4, 128), 96, "split_half", "full", True),
        ((128, 4, 128), 96, "split_half", "half", True),
        ((2, 64, 3, 64), 64, "interleaved", "half", True),
        ((2, 64, 3, 64), 48, "interleaved", "full", True),
        ((32, 2, 128), 96, "split_half", "full", False),
    ],
)
def test_fused_rope_xpu_matches_reference(shape, rotary_dim, layout, freq_mode, head_broadcast):
    torch.manual_seed(0)
    x = torch.randn(*shape, device="xpu", dtype=torch.bfloat16)
    width = rotary_dim if freq_mode == "full" else rotary_dim // 2
    freq_shape = shape[:-2] + (width,) if head_broadcast else shape[:-1] + (width,)
    cos = torch.rand(*freq_shape, device="xpu", dtype=torch.float32)
    sin = torch.rand(*freq_shape, device="xpu", dtype=torch.float32)
    got = apply_real_rope_triton(x, cos, sin, rotary_dim, layout)
    assert got is not None
    ref = _reference_real_rope(x, cos, sin, rotary_dim, layout)
    assert (got.float() - ref.float()).abs().max().item() <= 2e-2


@pytest.mark.skipif(
    not (triton_rope.HAS_TRITON and getattr(torch, "xpu", None) and torch.xpu.is_available()),
    reason="fused RoPE kernel requires a Triton-capable XPU",
)
def test_torch_real_rope_uses_fused_kernel_on_xpu(monkeypatch):
    calls = []
    original = triton_rope.apply_real_rope_triton
    import lightx2v.common.ops.rope.torch_rope as torch_rope_module

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(torch_rope_module, "apply_real_rope_triton", spy)
    x = torch.randn(64, 2, 128, device="xpu", dtype=torch.bfloat16)
    cos = torch.rand(64, 96, device="xpu", dtype=torch.float32)
    sin = torch.rand(64, 96, device="xpu", dtype=torch.float32)
    rope = TorchRealRope(layout="split_half", compute_dtype=torch.float32)
    out = rope.apply_single(x, (cos, sin), rotary_dim=96)
    assert calls == [True]
    assert out.shape == x.shape and out.dtype == x.dtype
