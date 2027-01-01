"""Ascend NPU parity and guard tests for universal Triton pointwise ops."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:
    torch_npu = None

from lightx2v.common.ops import silu_mul as silu_mul_mod
from lightx2v.common.ops._triton import TRITON_POINTWISE_DEVICES, is_plain_npu_nd, triton
from lightx2v.common.ops.indexed_modulation import indexed_affine
from lightx2v.common.ops.silu_mul import fused_silu_mul, silu_mul

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
_NPU_ONLY = pytest.mark.skipif(not _HAS_NPU, reason="Requires Ascend NPU")
_NPU_TRITON_ONLY = pytest.mark.skipif(not (_HAS_NPU and triton is not None), reason="Requires Ascend NPU with Triton")


def test_triton_pointwise_devices_includes_npu():
    if triton is not None:
        assert "npu" in TRITON_POINTWISE_DEVICES
    else:
        assert TRITON_POINTWISE_DEVICES == ()


@_NPU_ONLY
@pytest.mark.parametrize("modulate", [True, False])
@pytest.mark.parametrize(
    "rows,width,dtype,scale_dtype,chunked",
    [
        (64, 3072, torch.bfloat16, torch.bfloat16, False),
        (128, 4096, torch.bfloat16, torch.bfloat16, True),
        (33, 1536, torch.float16, torch.float16, False),
        (16, 17, torch.bfloat16, torch.float32, False),
        (1, 1, torch.bfloat16, torch.bfloat16, False),
        (0, 3072, torch.bfloat16, torch.bfloat16, False),
        (16, 0, torch.bfloat16, torch.bfloat16, False),
        (70000, 64, torch.bfloat16, torch.bfloat16, False),
    ],
)
def test_indexed_affine_npu_parity(modulate, rows, width, dtype, scale_dtype, chunked):
    torch.manual_seed(42)
    x = torch.randn(rows, width, device="npu", dtype=dtype)
    if chunked:
        packed = torch.randn(16, width * 6, device="npu", dtype=scale_dtype) * 0.2
        scale, bias_tbl = packed.chunk(6, dim=-1)[:2]
        bias = bias_tbl if modulate else torch.randn(rows, width, device="npu", dtype=scale_dtype) * 0.2
    else:
        scale = torch.randn(16, width, device="npu", dtype=scale_dtype) * 0.2
        bias = torch.randn(16 if modulate else rows, width, device="npu", dtype=scale_dtype) * 0.2
    indices = torch.randint(0, 16, (rows,), device="npu", dtype=torch.int64)

    with torch.no_grad():
        out = indexed_affine(x, scale, bias, indices, modulate=modulate)
        sc = scale.index_select(0, indices)
        ref = x * (1.0 + sc) + bias.index_select(0, indices) if modulate else bias + sc * x
    if dtype == scale_dtype == torch.bfloat16:
        assert torch.equal(out, ref)
    else:
        torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)


@_NPU_ONLY
@pytest.mark.parametrize(
    "rows,width,dtype,packed",
    [
        (64, 8192, torch.bfloat16, False),
        (33, 12288, torch.bfloat16, True),
        (16, 1536, torch.float16, False),
        (16, 17, torch.float32, False),
        (1, 1, torch.bfloat16, False),
        (0, 4096, torch.bfloat16, False),
        (16, 0, torch.bfloat16, False),
        (70000, 64, torch.bfloat16, False),
    ],
)
def test_silu_mul_npu_parity(rows, width, dtype, packed):
    torch.manual_seed(43)
    if packed:
        both = torch.randn(rows, width * 2, device="npu", dtype=dtype)
        gate, value = both.chunk(2, dim=-1)
    else:
        gate = torch.randn(rows, width, device="npu", dtype=dtype)
        value = torch.randn(rows, width, device="npu", dtype=dtype)

    with torch.no_grad():
        ref = value * F.silu(gate)
        torch.testing.assert_close(silu_mul(gate, value).float(), ref.float(), atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(fused_silu_mul(gate, value).float(), ref.float(), atol=2e-2, rtol=1e-2)


@_NPU_TRITON_ONLY
def test_npu_guards_fractal_nz_strided_autograd_and_compile():
    x = torch.randn(16, 64, device="npu", dtype=torch.bfloat16)
    scale = torch.randn(4, 64, device="npu", dtype=torch.bfloat16)
    bias = torch.randn(4, 64, device="npu", dtype=torch.bfloat16)
    indices = torch.randint(0, 4, (16,), device="npu", dtype=torch.int64)
    ref_ia = x * (1.0 + scale.index_select(0, indices)) + bias.index_select(0, indices)
    ref_sm = x * F.silu(x)

    class _TrapKernel:
        def __getitem__(self, grid):
            raise AssertionError(f"Triton kernel must not launch (grid={grid})")

    # 1. FRACTAL_NZ (format 29) must fall back to eager cleanly.
    with (
        torch.no_grad(),
        patch.object(torch_npu, "get_npu_format", return_value=29),
        patch("lightx2v.common.ops.indexed_modulation._indexed_affine_triton", side_effect=AssertionError("must bypass Triton")),
        patch.object(silu_mul_mod, "_silu_mul_npu_kernel", _TrapKernel()),
        patch.object(silu_mul_mod, "_silu_mul_kernel", _TrapKernel()),
    ):
        assert not is_plain_npu_nd(x)
        assert torch.equal(indexed_affine(x, scale, bias, indices, modulate=True), ref_ia)
        torch.testing.assert_close(silu_mul(x, x).float(), ref_sm.float(), atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(fused_silu_mul(x, x).float(), ref_sm.float(), atol=2e-2, rtol=1e-2)

    # 2. Non-unit inner stride must fall back to eager.
    x_t = torch.randn(64, 16, device="npu", dtype=torch.bfloat16).t()
    assert x_t.stride(-1) != 1
    with (
        torch.no_grad(),
        patch("lightx2v.common.ops.indexed_modulation._indexed_affine_triton", side_effect=AssertionError("must bypass Triton")),
        patch.object(silu_mul_mod, "_silu_mul_npu_kernel", _TrapKernel()),
    ):
        torch.testing.assert_close(
            indexed_affine(x_t, scale, bias, indices, modulate=True).float(),
            (x_t * (1.0 + scale.index_select(0, indices)) + bias.index_select(0, indices)).float(),
            atol=1e-2,
            rtol=1e-2,
        )
        torch.testing.assert_close(fused_silu_mul(x_t, x_t).float(), (x_t * F.silu(x_t)).float(), atol=2e-2, rtol=1e-2)

    # 3. Autograd enabled and torch.compiler.is_compiling() must bypass NPU Triton.
    x_g = x.clone().requires_grad_(True)
    with (
        patch("lightx2v.common.ops.indexed_modulation._indexed_affine_triton", side_effect=AssertionError("must bypass Triton")),
        patch.object(silu_mul_mod, "_silu_mul_npu_kernel", _TrapKernel()),
    ):
        (indexed_affine(x_g, scale, bias, indices, modulate=True) + fused_silu_mul(x_g, x_g)).sum().backward()
    assert x_g.grad is not None and torch.isfinite(x_g.grad).all()

    with (
        torch.no_grad(),
        patch("torch.compiler.is_compiling", return_value=True),
        patch("lightx2v.common.ops.indexed_modulation._indexed_affine_triton", side_effect=AssertionError("must bypass Triton")),
        patch.object(silu_mul_mod, "_silu_mul_npu_kernel", _TrapKernel()),
    ):
        assert not is_plain_npu_nd(x)
        assert torch.equal(indexed_affine(x, scale, bias, indices, modulate=True), ref_ia)
        torch.testing.assert_close(fused_silu_mul(x, x).float(), ref_sm.float(), atol=2e-2, rtol=1e-2)
