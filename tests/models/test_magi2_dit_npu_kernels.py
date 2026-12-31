# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MAGI-2 DiT Ascend NPU Triton kernels (SwiGLU7 & Ulysses SP OutGate)."""

from __future__ import annotations

import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _swiglu7_ref(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    g = xf[..., ::2].clamp(max=7.0)
    u = xf[..., 1::2].clamp(min=-7.0, max=7.0)
    return (g * torch.sigmoid(1.702 * g) * (u + 1.0)).to(x.dtype)


def test_magi2_dit_npu_rejects_cpu() -> None:
    from lightx2v.models.networks.magi2.npu_dit_triton import can_use_npu_triton

    x = torch.randn((4, 128), dtype=torch.bfloat16)
    with torch.no_grad():
        assert not can_use_npu_triton(x)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [(1, 6), (1, 128), (17, 2002), (17, 6144), (2, 128, 8192), (70000, 256)],
)
def test_magi2_swiglu7_interleaved_npu_parity(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    from lightx2v.models.networks.magi2.npu_dit_triton import magi2_swiglu7_interleaved_npu

    dev = torch.device("npu")
    torch.manual_seed(42)
    x = torch.randn(shape, device=dev, dtype=dtype)
    with torch.no_grad():
        got = magi2_swiglu7_interleaved_npu(x)
        ref = _swiglu7_ref(x)
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_magi2_swiglu7_interleaved_npu_noncontiguous_and_odd() -> None:
    from lightx2v.models.networks.magi2.npu_dit_triton import magi2_swiglu7_interleaved_npu

    dev = torch.device("npu")
    torch.manual_seed(5)
    x_nc = torch.randn((32, 16, 128), device=dev, dtype=torch.bfloat16).transpose(0, 1)
    assert not x_nc.is_contiguous()
    with torch.no_grad():
        got = magi2_swiglu7_interleaved_npu(x_nc)
        ref = _swiglu7_ref(x_nc)
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    with pytest.raises(ValueError, match="even last dimension"):
        magi2_swiglu7_interleaved_npu(torch.randn((4, 5), device=dev, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="even last dimension"):
        magi2_swiglu7_interleaved_npu(torch.randn((4, 1), device=dev, dtype=torch.bfloat16))


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "sp_size,local_h,seq_local",
    [(1, 48, 1), (1, 48, 17), (2, 24, 64), (4, 12, 129), (2, 13, 33), (1, 16, 70000)],
)
def test_magi2_unpack_out_gate_npu_parity(sp_size: int, local_h: int, seq_local: int, dtype: torch.dtype) -> None:
    from lightx2v.models.networks.magi2.npu_dit_triton import magi2_unpack_out_gate_npu

    dev = torch.device("npu")
    torch.manual_seed(7)
    num_q = sp_size * local_h
    recv = torch.randn((sp_size, seq_local, local_h, 128), device=dev, dtype=dtype)
    # Test non-trivial gate row stride via column slice
    gate_full = torch.randn((seq_local, num_q + 8), device=dev, dtype=dtype)
    gate = gate_full[:, :num_q]
    with torch.no_grad():
        got = magi2_unpack_out_gate_npu(recv, gate)
        unpacked = recv.permute(1, 0, 2, 3).reshape(seq_local, num_q, 128)
        ref = (unpacked.float() * torch.sigmoid(gate.float()).unsqueeze(-1)).to(dtype).reshape(seq_local, num_q * 128)
    atol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(got, ref, atol=atol, rtol=atol)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_magi2_unpack_out_gate_npu_noncontiguous_and_validation() -> None:
    from lightx2v.models.networks.magi2.npu_dit_triton import magi2_unpack_out_gate_npu

    dev = torch.device("npu")
    torch.manual_seed(9)
    recv_nc = torch.randn((32, 2, 12, 128), device=dev, dtype=torch.bfloat16).transpose(0, 1)
    gate_nc = torch.randn((24, 32), device=dev, dtype=torch.bfloat16).t()
    assert not recv_nc.is_contiguous()
    assert gate_nc.stride(1) != 1
    with torch.no_grad():
        got = magi2_unpack_out_gate_npu(recv_nc, gate_nc)
        unpacked = recv_nc.permute(1, 0, 2, 3).reshape(32, 24, 128)
        ref = (unpacked.float() * torch.sigmoid(gate_nc.float()).unsqueeze(-1)).to(torch.bfloat16).reshape(32, 24 * 128)
    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)

    with pytest.raises(ValueError, match="Expected 2D gate"):
        magi2_unpack_out_gate_npu(
            torch.randn((2, 8, 4, 128), device=dev, dtype=torch.bfloat16),
            torch.randn((8, 1), device=dev, dtype=torch.bfloat16),
        )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_magi2_dit_npu_guards_and_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightx2v.models.networks.magi2.npu_dit_triton import (
        can_use_npu_triton,
        magi2_swiglu7_interleaved_npu,
        magi2_unpack_out_gate_npu,
    )

    dev = torch.device("npu")
    x = torch.randn((4, 128), device=dev, dtype=torch.bfloat16)
    assert not can_use_npu_triton(x)  # grad enabled
    with torch.no_grad():
        assert can_use_npu_triton(x)
        assert not can_use_npu_triton(x.cpu())
        assert not can_use_npu_triton(x.to(torch.int32))
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert not can_use_npu_triton(x)
        monkeypatch.undo()
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            assert can_use_npu_triton(x)
            torch.testing.assert_close(
                magi2_swiglu7_interleaved_npu(x),
                _swiglu7_ref(x),
                atol=2e-2,
                rtol=2e-2,
            )
        e_sw = magi2_swiglu7_interleaved_npu(torch.empty((0, 128), device=dev, dtype=torch.bfloat16))
        assert e_sw.shape == (0, 64)
        for sp_e, t_e, h_e in ((0, 4, 8), (1, 0, 8), (1, 4, 0)):
            e_og = magi2_unpack_out_gate_npu(
                torch.empty((sp_e, t_e, h_e, 128), device=dev, dtype=torch.bfloat16),
                torch.empty((t_e, sp_e * h_e), device=dev, dtype=torch.bfloat16),
            )
            assert e_og.shape == (t_e, sp_e * h_e * 128)
