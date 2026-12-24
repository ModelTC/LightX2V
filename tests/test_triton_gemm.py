import pytest
import torch
import torch.nn.functional as F

from lightx2v.common.ops.mm import triton_gemm
from lightx2v.common.ops.mm.triton_gemm import (
    GemmLaunchConfig,
    triton_gemm_launch_config,
    triton_linear,
)

HAS_XPU = bool(getattr(torch, "xpu", None) and torch.xpu.is_available())


def test_gemm_launch_config_shape_regimes():
    assert triton_gemm_launch_config("xpu", m=128, n=512, k=64) == GemmLaunchConfig(128, 128, 64, 16, 2, 8)
    assert triton_gemm_launch_config(torch.device("xpu"), m=4096, n=28672, k=5376) == GemmLaunchConfig(
        128, 512, 32, 32, 2, 8
    )
    assert triton_gemm_launch_config("xpu", m=4096, n=5376, k=5376) == GemmLaunchConfig(128, 256, 32, 16, 2, 8)
    assert triton_gemm_launch_config("cuda", m=4096, n=4096, k=4096) == GemmLaunchConfig(128, 128, 64, 8, 3, 8)


def test_triton_linear_rejects_unsupported_inputs_without_launch():
    x = torch.randn(16, 64)
    weight = torch.randn(128, 64)
    assert triton_linear(x, weight) is None  # CPU tensor
    assert triton_linear(x.to(torch.bfloat16), torch.randn(128, 60).to(torch.bfloat16)) is None
    assert triton_linear(x.to(torch.bfloat16), torch.randn(128, 64).to(torch.bfloat16), bias=torch.randn(3)) is None
    assert triton_linear(x.to(torch.bfloat16).unsqueeze(0), weight.to(torch.bfloat16)) is None


@pytest.mark.skipif(
    not (triton_gemm.HAS_TRITON and triton_gemm.HAS_TENSOR_DESCRIPTOR_API and HAS_XPU),
    reason="descriptor GEMM requires Triton descriptor support on XPU",
)
@pytest.mark.parametrize(
    "m,n,k,use_bias,weight_layout",
    [
        (17, 128, 96, False, "nk"),
        (300, 256, 128, True, "nk"),
        (5, 64, 32, True, "nk"),
        (64, 64, 40, False, "kn_view"),
        (257, 384, 64, True, "kn_view"),
    ],
)
def test_triton_linear_matches_f_linear_on_xpu(m, n, k, use_bias, weight_layout):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="xpu", dtype=torch.bfloat16)
    weight = torch.randn(n, k, device="xpu", dtype=torch.bfloat16)
    bias = torch.randn(n, device="xpu", dtype=torch.bfloat16) if use_bias else None
    ref = F.linear(x, weight, bias)
    arg_weight = weight if weight_layout == "nk" else weight.t()
    out = triton_linear(x, arg_weight, bias)
    assert out is not None
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert (out.float() - ref.float()).abs().max().item() <= 0.05


@pytest.mark.skipif(
    not (triton_gemm.HAS_TRITON and triton_gemm.HAS_TENSOR_DESCRIPTOR_API and HAS_XPU),
    reason="descriptor GEMM requires Triton descriptor support on XPU",
)
def test_triton_linear_falls_back_for_unaligned_k_on_xpu():
    x = torch.randn(8, 33, device="xpu", dtype=torch.bfloat16)
    weight = torch.randn(64, 33, device="xpu", dtype=torch.bfloat16)
    assert triton_linear(x, weight) is None
