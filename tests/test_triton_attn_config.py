from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from lightx2v.common.ops.attn.kernels import sla_kernel, sla_kernel_ar
from lightx2v.common.ops.attn.utils import triton_attn_config
from lightx2v.common.ops.attn.utils.triton_attn_config import (
    LaunchConfig,
    supports_tensor_descriptor,
    triton_attn_launch_config,
)


def test_launch_config_preserves_cuda_and_non_xpu_defaults():
    for device in ("cuda", torch.device("cuda:0"), "cpu", "meta"):
        assert triton_attn_launch_config(
            device,
            head_dim=128,
            block_m=64,
            block_n=64,
            cuda_num_warps=8,
            cuda_num_stages=3,
        ) == LaunchConfig(8, 3)
        assert triton_attn_launch_config(
            device,
            head_dim=64,
            block_m=128,
            block_n=128,
            cuda_num_warps=4,
            cuda_num_stages=5,
        ) == LaunchConfig(4, 5)


def test_launch_config_xpu_heuristic_uses_shallow_pipeline():
    # Large tiles / head_dim: 16 warps, 2 stages (measured on Arc Pro B70).
    assert triton_attn_launch_config(
        "xpu",
        head_dim=128,
        block_m=64,
        block_n=64,
        cuda_num_warps=8,
        cuda_num_stages=3,
    ) == LaunchConfig(16, 2)
    assert triton_attn_launch_config(
        torch.device("xpu:0"),
        head_dim=128,
        block_m=64,
        block_n=64,
        cuda_num_warps=4,
        cuda_num_stages=5,
    ) == LaunchConfig(16, 2)
    # Smaller head_dim / tiles: keep 8 warps but still cap the pipeline depth.
    assert triton_attn_launch_config(
        "xpu",
        head_dim=64,
        block_m=64,
        block_n=64,
        cuda_num_warps=4,
        cuda_num_stages=3,
    ) == LaunchConfig(8, 2)
    assert triton_attn_launch_config(
        "xpu",
        head_dim=128,
        block_m=32,
        block_n=32,
        cuda_num_warps=4,
        cuda_num_stages=3,
    ) == LaunchConfig(8, 2)


def test_xpu_forward_launch_options_no_cuda_capability_query():
    assert sla_kernel_ar._forward_launch_options(torch.device("xpu"), 128, 64, 64) == (
        16,
        2,
    )
    assert sla_kernel_ar._forward_launch_options("cpu", 128, 64, 64) == (4, 3)
    # CUDA default path is unchanged (SM120 128x128 keeps its 8/2 choice).
    if torch.cuda.is_available():
        assert sla_kernel_ar._forward_launch_options(
            torch.device("cuda"), 64, 64, 64
        ) == (4, 3)


def test_tensor_descriptor_support_requires_xpu_contiguous_aligned():
    assert not supports_tensor_descriptor(torch.empty(4, 128))
    assert not supports_tensor_descriptor(torch.empty(4, 128, device="meta"))
    assert not supports_tensor_descriptor(torch.empty(8, 128).t())
    if not triton_attn_config.HAS_TENSOR_DESCRIPTOR_API:
        assert not supports_tensor_descriptor(torch.empty(4, 128))


def test_sla_forward_falls_back_to_pointer_kernel_outside_xpu(monkeypatch):
    launch = MagicMock()
    monkeypatch.setattr(sla_kernel, "_attn_fwd", launch)
    q = torch.empty(1, 2, 64, 64)
    lut = torch.zeros(1, 2, 1, 1, dtype=torch.int32)
    ctx = SimpleNamespace(save_for_backward=lambda *args: None)
    output = sla_kernel._attention.forward(ctx, q, q, q, lut, lut, 1, 64, 64)
    assert output.shape == q.shape
    launch.__getitem__.return_value.assert_called_once()


def test_sla_ar_forward_falls_back_to_pointer_kernel_outside_xpu(monkeypatch):
    launch = MagicMock()
    monkeypatch.setattr(sla_kernel_ar, "_attn_fwd", launch)
    q = torch.empty(1, 128, 2, 64)
    k = torch.empty(1, 256, 2, 64)
    lut = torch.zeros(1, 2, 2, 1, dtype=torch.int32)
    ctx = SimpleNamespace(save_for_backward=lambda *args: None)
    output = sla_kernel_ar._attention_ar.forward(ctx, q, k, k, lut, lut, 1, 64, 64)
    assert output.shape == q.shape
    launch.__getitem__.return_value.assert_called_once()
