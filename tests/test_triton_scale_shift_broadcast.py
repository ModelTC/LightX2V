"""Regression tests for 4D [B|1, F, 1, C] scale/shift broadcasting in Triton modulation kernels (#1791)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

CASES = [
    (2, 2, 3, 64, 1),  # SB=1, B>=2
    (2, 1, 4, 128, 2),  # F=1, per-batch [B,1,1,C]
    (3, 3, 2, 128, 1),  # SB=1, B>=2, F>1
    (2, 3, 2, 128, 2),  # regular [B,F,1,C]
]


def _ref_mod(x, scale, shift, B, F, FS, C):
    return (x.view(B, F, FS, C) * (1 + scale) + shift).view(B, F * FS, C)


@pytest.mark.parametrize("B,F,FS,C,SB", CASES)
def test_wan_fuse_scale_shift_kernel_4d(B, F, FS, C, SB):
    from lightx2v.models.networks.wan.infer.triton_ops import fuse_scale_shift_kernel

    torch.manual_seed(0)
    x = torch.randn(B, F * FS, C, device="cuda")
    scale = torch.randn(SB, F, 1, C, device="cuda")
    shift = torch.randn(SB, F, 1, C, device="cuda")
    out = fuse_scale_shift_kernel(x, scale, shift)
    torch.testing.assert_close(out, _ref_mod(x, scale, shift, B, F, FS, C))


@pytest.mark.parametrize("B,F,FS,C,SB", CASES)
def test_ltx2_fused_rmsnorm_modulate_4d(B, F, FS, C, SB):
    from lightx2v.models.networks.ltx2.infer.triton_ops import fused_rmsnorm_modulate

    torch.manual_seed(0)
    x = torch.randn(B, F * FS, C, device="cuda")
    scale = torch.randn(SB, F, 1, C, device="cuda")
    shift = torch.randn(SB, F, 1, C, device="cuda")
    out = fused_rmsnorm_modulate(x, scale, shift, eps=1e-6)
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(out, _ref_mod(normed, scale, shift, B, F, FS, C), rtol=1e-4, atol=1e-5)
