"""Parity, guard, integration, and platform-boundary tests for Ascend NPU LTX-2 RMSNorm+Modulate."""

from __future__ import annotations

import ast
import pathlib
import sys
import types
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from lightx2v_platform.ops.norm.ascend_npu import ltx2_rmsnorm_modulate_triton as npu_mod

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _ref_rmsnorm_modulate(
    x,
    scale,
    shift,
    weight=None,
    bias=None,
    eps=1e-6,
    *,
    round_intermediate: bool = False,
):
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        normed = normed * weight.float()
    if bias is not None:
        normed = normed + bias.float()

    if scale.ndim == 4:
        _, seq_len, _ = x.shape
        num_frames = scale.shape[1]
        frame_len = seq_len // num_frames
        sc = scale.squeeze(2).repeat_interleave(frame_len, dim=1)
        sh = shift.squeeze(2).repeat_interleave(frame_len, dim=1)
    else:
        sc = scale
        sh = shift

    if round_intermediate:
        return normed.to(x.dtype) * (1 + sc) + sh
    return (normed * (1.0 + sc.float()) + sh.float()).to(x.dtype)


def test_cpu_rejection_and_boundary_invariants():
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    sc = torch.randn(1, 128, dtype=torch.bfloat16)
    sh = torch.randn(1, 128, dtype=torch.bfloat16)
    assert not npu_mod.can_use_fused_rmsnorm_modulate(x, sc, sh)

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    # 1) No NPU/Ascend leaks into lightx2v/ files we touch
    for rel in (
        "lightx2v/models/networks/ltx2/infer/triton_ops.py",
        "lightx2v/models/networks/ltx2/infer/transformer_infer.py",
    ):
        src = (repo_root / rel).read_text()
        for forbidden in ("torch_npu", "ascend_npu", "is_npu", "ltx2_rmsnorm_modulate_triton"):
            assert forbidden not in src, f"Forbidden platform token {forbidden!r} in {rel}"

    # 2) No reverse imports from lightx2v.* inside lightx2v_platform/ops/norm/
    for rel in (
        "lightx2v_platform/ops/norm/__init__.py",
        "lightx2v_platform/ops/norm/ascend_npu/ltx2_rmsnorm_modulate_triton.py",
    ):
        tree = ast.parse((repo_root / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("lightx2v.") and alias.name != "lightx2v"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("lightx2v.") and node.module != "lightx2v"


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("c", [128, 2048, 3072, 4096])
@pytest.mark.parametrize("scale_kind", ["bc_2d", "tok_2d", "bc_3d", "tok_3d", "tok_2d_on_3d", "frame_4d"])
def test_ltx2_rmsnorm_modulate_npu_parity(dtype, c, scale_kind):
    dev = torch.device("npu:0")
    torch.manual_seed(42)

    if scale_kind in ("bc_2d", "tok_2d"):
        m = 37
        x = torch.randn(m, c, device=dev, dtype=dtype)
        s_rows = 1 if scale_kind == "bc_2d" else m
        sc = torch.randn(s_rows, c, device=dev, dtype=dtype)
        sh = torch.randn(s_rows, c, device=dev, dtype=dtype)
    elif scale_kind == "bc_3d":
        b, seq_len = 2, 19
        x = torch.randn(b, seq_len, c, device=dev, dtype=dtype)
        sc = torch.randn(b, 1, c, device=dev, dtype=dtype)
        sh = torch.randn(b, 1, c, device=dev, dtype=dtype)
    elif scale_kind == "tok_3d":
        b, seq_len = 2, 19
        x = torch.randn(b, seq_len, c, device=dev, dtype=dtype)
        sc = torch.randn(b, seq_len, c, device=dev, dtype=dtype)
        sh = torch.randn(b, seq_len, c, device=dev, dtype=dtype)
    elif scale_kind == "tok_2d_on_3d":
        # B == L edge case: PyTorch broadcasts 2D [L, C] along trailing seq_len, NOT batch!
        b, seq_len = 4, 4
        x = torch.randn(b, seq_len, c, device=dev, dtype=dtype)
        sc = torch.randn(seq_len, c, device=dev, dtype=dtype)
        sh = torch.randn(seq_len, c, device=dev, dtype=dtype)
    else:
        b, num_frames, frame_len = 2, 4, 7
        x = torch.randn(b, num_frames * frame_len, c, device=dev, dtype=dtype)
        sc = torch.randn(b, num_frames, 1, c, device=dev, dtype=dtype)
        sh = torch.randn(b, num_frames, 1, c, device=dev, dtype=dtype)

    strict = scale_kind != "frame_4d"
    for round_mid in (False, True):
        ref = _ref_rmsnorm_modulate(x, sc, sh, eps=1e-6, round_intermediate=round_mid)
        got = npu_mod.fused_rmsnorm_modulate(
            x,
            sc,
            sh,
            eps=1e-6,
            strict_broadcast=strict,
            round_intermediate=round_mid,
        )
        atol = 6.25e-2 if dtype == torch.bfloat16 else (1.5e-2 if dtype == torch.float16 else 1e-4)
        rtol = 1.6e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)
        torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)
        assert F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0) > 0.9999


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("c", [2048, 4096])
def test_ltx2_rmsnorm_modulate_with_weight_bias_out_and_large_rows(c):
    dev = torch.device("npu:0")
    torch.manual_seed(42)

    # Weight + bias + pre-allocated out (and exact in-place out=x)
    x = torch.randn(2, 16, c, device=dev, dtype=torch.bfloat16)
    sc = torch.randn(1, 4, 1, c, device=dev, dtype=torch.bfloat16)
    sh = torch.randn(1, 4, 1, c, device=dev, dtype=torch.bfloat16)
    w = torch.randn(c, device=dev, dtype=torch.bfloat16)
    b = torch.randn(c, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(x)

    ref = _ref_rmsnorm_modulate(x, sc, sh, weight=w, bias=b, eps=1e-5, round_intermediate=False)
    got = npu_mod.fused_rmsnorm_modulate(x, sc, sh, weight=w, bias=b, eps=1e-5, out=out)
    assert got.data_ptr() == out.data_ptr()
    torch.testing.assert_close(got, ref, atol=6.25e-2, rtol=1.6e-2)

    # Exact in-place out=x
    x_inplace = x.clone()
    got_ip = npu_mod.fused_rmsnorm_modulate(x_inplace, sc, sh, weight=w, bias=b, eps=1e-5, out=x_inplace)
    assert got_ip.data_ptr() == x_inplace.data_ptr()
    torch.testing.assert_close(got_ip, ref, atol=6.25e-2, rtol=1.6e-2)

    # > 65535 rows persistent grid check (upstream grid=(M,) overflows 65535 on Ascend)
    if c == 2048:
        xl = torch.randn(70000, 128, device=dev, dtype=torch.bfloat16)
        scl = torch.randn(1, 128, device=dev, dtype=torch.bfloat16)
        shl = torch.randn(1, 128, device=dev, dtype=torch.bfloat16)
        ref_l = _ref_rmsnorm_modulate(xl, scl, shl, eps=1e-6, round_intermediate=False)
        got_l = npu_mod.fused_rmsnorm_modulate(xl, scl, shl, eps=1e-6)
        torch.testing.assert_close(got_l, ref_l, atol=6.25e-2, rtol=1.6e-2)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_ltx2_rmsnorm_modulate_guards_overlap_and_norm_helper():
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    x = torch.randn(32, 4096, device=dev, dtype=torch.bfloat16)
    sc = torch.randn(1, 4096, device=dev, dtype=torch.bfloat16)
    sh = torch.randn(1, 4096, device=dev, dtype=torch.bfloat16)

    # torch.compile guard
    with mock.patch("torch.compiler.is_compiling", return_value=True):
        assert not npu_mod.can_use_fused_rmsnorm_modulate(x, sc, sh)

    # requires_grad guard
    assert not npu_mod.can_use_fused_rmsnorm_modulate(x.clone().requires_grad_(True), sc, sh)

    # Invalid eps guards
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf"), True):
        assert not npu_mod.can_use_fused_rmsnorm_modulate(x, sc, sh, eps=bad_eps)

    # Partial storage overlap guards (out overlapping x or scale with offset)
    buf = torch.randn(34, 4096, device=dev, dtype=torch.bfloat16)
    assert not npu_mod.can_use_fused_rmsnorm_modulate(buf[:32], sc, sh, out=buf[1:33])
    assert not npu_mod.can_use_fused_rmsnorm_modulate(x, buf[1:2], sh, out=buf[:32])
    # Broadcast / zero-stride out rejected
    expanded_out = torch.empty(1, 4096, device=dev, dtype=torch.bfloat16).expand(32, 4096)
    assert not npu_mod.can_use_fused_rmsnorm_modulate(x, sc, sh, out=expanded_out)

    # Strict broadcast rejects rank-raising scale (3D scale on 2D x) and mismatched 2D scale [B, C] on 3D [B, L, C]
    sc_3d = torch.randn(1, 1, 4096, device=dev, dtype=torch.bfloat16)
    assert not npu_mod.can_use_fused_rmsnorm_modulate(x, sc_3d, sc_3d, strict_broadcast=True)
    x_3d = torch.randn(2, 5, 128, device=dev, dtype=torch.bfloat16)
    sc_b = torch.randn(2, 128, device=dev, dtype=torch.bfloat16)
    assert not npu_mod.can_use_fused_rmsnorm_modulate(x_3d, sc_b, sc_b, strict_broadcast=True)

    # Non-NPU Triton backend guard (positive-only cache)
    saved_ready = npu_mod._NPU_TRITON_READY
    try:
        npu_mod._NPU_TRITON_READY = False
        fake_driver = types.SimpleNamespace(active=types.SimpleNamespace(get_current_target=lambda: types.SimpleNamespace(backend="cuda")))
        with mock.patch.object(npu_mod.triton.runtime, "driver", fake_driver):
            assert not npu_mod.can_use_fused_rmsnorm_modulate(x, sc, sh)
            assert not npu_mod._NPU_TRITON_READY
    finally:
        npu_mod._NPU_TRITON_READY = saved_ready

    # Cold ACLGraph capture guard before warmup, allowed after warmup, and
    # still blocked for another device index even when device 0 is warmed.
    saved_warmed = set(npu_mod._WARMED_SPECS)
    try:
        npu_mod._WARMED_SPECS.clear()
        with mock.patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
            assert not npu_mod.can_use_fused_rmsnorm_modulate(x, sc, sh)
        _ = npu_mod.fused_rmsnorm_modulate(x, sc, sh)
        with mock.patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
            assert npu_mod.can_use_fused_rmsnorm_modulate(x, sc, sh)
        other_dev_idx = (x.device.index or 0) + 1
        with (
            mock.patch.object(npu_mod, "_npu_device_index", return_value=other_dev_idx),
            mock.patch.object(torch.npu, "is_current_stream_capturing", return_value=True),
        ):
            assert not npu_mod.can_use_fused_rmsnorm_modulate(x, sc, sh)
    finally:
        npu_mod._WARMED_SPECS.clear()
        npu_mod._WARMED_SPECS.update(saved_warmed)

    # Norm helper safety guards: mixed precision, infer_dtype mismatch, TP norm, LayerNorm, hooks
    for bad_norm in (
        types.SimpleNamespace(weight=None, bias=None, eps=1e-6, sensitive_layer_dtype=torch.float32, infer_dtype=torch.bfloat16),
        types.SimpleNamespace(weight=None, bias=None, eps=1e-6, sensitive_layer_dtype=torch.float16, infer_dtype=torch.float16),
        types.SimpleNamespace(weight=None, bias=None, eps=1e-6, tp_size=2),
        types.SimpleNamespace(weight=None, bias=None, bias_name="norm.bias", eps=1e-6),
        types.SimpleNamespace(weight=None, bias=None, eps=1e-6, _forward_hooks={1: lambda *a: None}),
    ):
        assert npu_mod.try_fused_rmsnorm_modulate_with_norm(bad_norm, x, sc, sh) is None

    # Valid affine-free norm matches NpuRmsNormWeight semantics
    plain_norm = types.SimpleNamespace(
        weight=None,
        bias=None,
        eps=1e-6,
        sensitive_layer_dtype=torch.bfloat16,
        infer_dtype=torch.bfloat16,
    )
    got = npu_mod.try_fused_rmsnorm_modulate_with_norm(plain_norm, x, sc, sh)
    assert got is not None
    torch.testing.assert_close(
        got,
        _ref_rmsnorm_modulate(x, sc, sh, round_intermediate=True),
        atol=6.25e-2,
        rtol=1.6e-2,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
