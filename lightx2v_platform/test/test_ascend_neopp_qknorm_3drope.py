"""Tests for Ascend NPU persistent dual-RMSNorm + 3D Neox-RoPE backend (NeoPP)."""

from __future__ import annotations

import ast
import pathlib
import re
import types
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from lightx2v_platform.base import global_var
from lightx2v_platform.ops.rope import get_qk_norm_3drope_backend
from lightx2v_platform.ops.rope.ascend_npu import neopp_qknorm_3drope_triton as npu_mod
from lightx2v_platform.ops.rope.ascend_npu.neopp_qknorm_3drope_triton import (
    can_use_fused_qk_norm_3drope_npu,
    fused_qk_norm_3drope,
    try_fused_qk_norm_3drope,
    try_fused_qk_norm_3drope_from_norms,
)

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


class _FakeQwenNorm:
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6, *, sensitive_dtype=None):
        self.weight = weight
        self.eps = eps
        self.infer_dtype = weight.dtype
        self.sensitive_layer_dtype = sensitive_dtype if sensitive_dtype is not None else weight.dtype

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(-1, keepdim=True)
        return self.weight * (xf * torch.rsqrt(var + self.eps)).to(dtype)


def _eager_neopp_qk_norm_rope(q, k, wqt, wqhw, wkt, wkhw, cos_sin, *, hf_bf16=False, eps=1e-6):
    cos_t, sin_t, cos_h, sin_h, cos_w, sin_w = cos_sin
    nt_q, nhw_q = _FakeQwenNorm(wqt, eps), _FakeQwenNorm(wqhw, eps)
    nt_k, nhw_k = _FakeQwenNorm(wkt, eps), _FakeQwenNorm(wkhw, eps)

    if hf_bf16:

        def rotate(x, c, s):
            c3 = c.unsqueeze(0) if c.ndim == 2 else c
            s3 = s.unsqueeze(0) if s.ndim == 2 else s
            first, second = x.chunk(2, dim=-1)
            return x * c3.transpose(0, 1) + torch.cat((-second, first), dim=-1) * s3.transpose(0, 1)

        def norm_rope(x, nt, nhw):
            xt, xhw = x.chunk(2, dim=-1)
            h, w = nhw.apply(xhw).chunk(2, dim=-1)
            return torch.cat((rotate(nt.apply(xt), cos_t, sin_t), rotate(h, cos_h, sin_h), rotate(w, cos_w, sin_w)), dim=-1)

        return norm_rope(q, nt_q, nhw_q), norm_rope(k, nt_k, nhw_k)

    head_dim = q.shape[-1]
    half, quarter, eighth = head_dim // 2, head_dim // 4, head_dim // 8
    c_t = (cos_t.squeeze(0) if cos_t.ndim == 3 else cos_t)[:, :quarter].unsqueeze(1).float()
    s_t = (sin_t.squeeze(0) if sin_t.ndim == 3 else sin_t)[:, :quarter].unsqueeze(1).float()
    c_h = (cos_h.squeeze(0) if cos_h.ndim == 3 else cos_h)[:, :eighth].unsqueeze(1).float()
    s_h = (sin_h.squeeze(0) if sin_h.ndim == 3 else sin_h)[:, :eighth].unsqueeze(1).float()
    c_w = (cos_w.squeeze(0) if cos_w.ndim == 3 else cos_w)[:, :eighth].unsqueeze(1).float()
    s_w = (sin_w.squeeze(0) if sin_w.ndim == 3 else sin_w)[:, :eighth].unsqueeze(1).float()

    def _norm_rope(x, nt, nhw):
        x_t = nt.apply(x[..., :half])
        x_hw = nhw.apply(x[..., half:])
        x_t_h1, x_t_h2 = x_t[..., :quarter].float(), x_t[..., quarter:].float()
        x_h, x_w = x_hw[..., :quarter], x_hw[..., quarter:]
        x_h_h1, x_h_h2 = x_h[..., :eighth].float(), x_h[..., eighth:].float()
        x_w_h1, x_w_h2 = x_w[..., :eighth].float(), x_w[..., eighth:].float()
        return torch.cat(
            [
                x_t_h1 * c_t - x_t_h2 * s_t,
                x_t_h2 * c_t + x_t_h1 * s_t,
                x_h_h1 * c_h - x_h_h2 * s_h,
                x_h_h2 * c_h + x_h_h1 * s_h,
                x_w_h1 * c_w - x_w_h2 * s_w,
                x_w_h2 * c_w + x_w_h1 * s_w,
            ],
            dim=-1,
        ).to(q.dtype)

    return _norm_rope(q, nt_q, nhw_q), _norm_rope(k, nt_k, nhw_k)


def _make_inputs(seq, qh, kh, head_dim, device, *, hf_bf16=False, cs_2d=False):
    torch.manual_seed(42)
    half, quarter, eighth = head_dim // 2, head_dim // 4, head_dim // 8
    q = torch.randn(seq, qh, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(seq, kh, head_dim, device=device, dtype=torch.bfloat16)
    wqt = torch.randn(half, device=device, dtype=torch.bfloat16)
    wqhw = torch.randn(half, device=device, dtype=torch.bfloat16)
    wkt = torch.randn(half, device=device, dtype=torch.bfloat16)
    wkhw = torch.randn(half, device=device, dtype=torch.bfloat16)
    cs_dt = torch.bfloat16 if hf_bf16 else torch.float32
    ft = torch.randn(1, seq, quarter, device=device, dtype=cs_dt)
    fh = torch.randn(1, seq, eighth, device=device, dtype=cs_dt)
    fw = torch.randn(1, seq, eighth, device=device, dtype=cs_dt)
    cos_sin = tuple(
        t.squeeze(0).contiguous() if cs_2d else t.contiguous()
        for t in (
            torch.cat([ft.cos(), ft.cos()], dim=-1),
            torch.cat([ft.sin(), ft.sin()], dim=-1),
            torch.cat([fh.cos(), fh.cos()], dim=-1),
            torch.cat([fh.sin(), fh.sin()], dim=-1),
            torch.cat([fw.cos(), fw.cos()], dim=-1),
            torch.cat([fw.sin(), fw.sin()], dim=-1),
        )
    )
    return q, k, wqt, wqhw, wkt, wkhw, cos_sin


def test_platform_dispatch_and_cpu_rejection():
    orig = global_var.PLATFORM
    try:
        global_var.PLATFORM = "ascend_npu"
        assert get_qk_norm_3drope_backend() is npu_mod

        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert get_qk_norm_3drope_backend() is None

        global_var.PLATFORM = "cuda"
        assert get_qk_norm_3drope_backend() is None

        global_var.PLATFORM = None
        assert get_qk_norm_3drope_backend() is None
    finally:
        global_var.PLATFORM = orig

    q, k, wqt, wqhw, wkt, wkhw, cos_sin = _make_inputs(4, 8, 2, 128, torch.device("cpu"))
    assert not can_use_fused_qk_norm_3drope_npu(q, k, wqt, wqhw, wkt, wkhw, *cos_sin)
    assert not try_fused_qk_norm_3drope(q, k, wqt, wqhw, wkt, wkhw, *cos_sin)
    with pytest.raises(ValueError):
        fused_qk_norm_3drope(q, k, wqt, wqhw, wkt, wkhw, *cos_sin)

    if npu_mod.triton is not None:
        npu_mod._has_npu_triton_backend.cache_clear()
        try:
            fake_driver = types.SimpleNamespace(active=types.SimpleNamespace(get_current_target=lambda: types.SimpleNamespace(backend="cuda")))
            with mock.patch.object(npu_mod.triton.runtime, "driver", fake_driver):
                assert not npu_mod._has_npu_triton_backend()
        finally:
            npu_mod._has_npu_triton_backend.cache_clear()


def test_two_sided_platform_boundary_ast():
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    word_pat = re.compile(r"(?:^|[^a-z])(npu|ascend|torch_npu)(?:$|[^a-z])")

    # 1. Touched lightx2v/ files must not introduce NPU/Ascend identifier references.
    for rel in (
        "lightx2v/common/ops/norm/rms_norm_weight.py",
        "lightx2v/models/networks/neopp/weights/transformer_weights.py",
        "lightx2v/models/networks/neopp/infer/transformer_infer.py",
    ):
        p = repo_root / rel
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            tokens = []
            if isinstance(node, ast.Name):
                tokens.append(node.id)
            elif isinstance(node, ast.Attribute):
                tokens.append(node.attr)
            for tok in tokens:
                normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tok).lower()
                assert not word_pat.search(normalized), f"Forbidden platform identifier {tok!r} in {rel}"

    # 2. lightx2v_platform/ops/rope/ must have zero imports from lightx2v.*
    for rel in (
        "lightx2v_platform/ops/rope/__init__.py",
        "lightx2v_platform/ops/rope/ascend_npu/neopp_qknorm_3drope_triton.py",
    ):
        p = repo_root / rel
        ptree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(ptree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("lightx2v.") and alias.name != "lightx2v"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("lightx2v.") and mod != "lightx2v"


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("hf_bf16", [False, True])
@pytest.mark.parametrize("cs_2d", [False, True])
@pytest.mark.parametrize(
    "seq,qh,kh,head_dim",
    [
        (1, 1, 1, 64),
        (17, 6, 2, 128),
        (65, 16, 4, 128),
        (129, 32, 8, 128),
        (33, 40, 8, 128),
        (19, 8, 2, 256),
    ],
)
def test_fused_qk_norm_3drope_npu_parity(seq: int, qh: int, kh: int, head_dim: int, cs_2d: bool, hf_bf16: bool):
    dev = torch.device("npu:0")
    q0, k0, wqt, wqhw, wkt, wkhw, cos_sin = _make_inputs(seq, qh, kh, head_dim, dev, hf_bf16=hf_bf16, cs_2d=cs_2d)
    q_ref, k_ref = _eager_neopp_qk_norm_rope(q0, k0, wqt, wqhw, wkt, wkhw, cos_sin, hf_bf16=hf_bf16)

    q_got, k_got = q0.clone(), k0.clone()
    fused_qk_norm_3drope(q_got, k_got, wqt, wqhw, wkt, wkhw, *cos_sin, eps=1e-6, hf_generation_bf16=hf_bf16)

    torch.testing.assert_close(q_got, q_ref, atol=6.25e-2, rtol=1.6e-2)
    torch.testing.assert_close(k_got, k_ref, atol=6.25e-2, rtol=1.6e-2)
    assert F.cosine_similarity(q_got.float().flatten(), q_ref.float().flatten(), dim=0) > 0.9999
    assert F.cosine_similarity(k_got.float().flatten(), k_ref.float().flatten(), dim=0) > 0.9999


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_large_seq_above_65535_total_heads():
    """Verify persistent grid handles seq*(qh+kh) > 65535 without grid overflow."""
    dev = torch.device("npu:0")
    # 2049 * (32 + 8) = 81960 > 65535
    q0, k0, wqt, wqhw, wkt, wkhw, cos_sin = _make_inputs(2049, 32, 8, 128, dev, hf_bf16=False)
    q_ref, k_ref = _eager_neopp_qk_norm_rope(q0, k0, wqt, wqhw, wkt, wkhw, cos_sin, hf_bf16=False)
    q_got, k_got = q0.clone(), k0.clone()
    fused_qk_norm_3drope(q_got, k_got, wqt, wqhw, wkt, wkhw, *cos_sin, eps=1e-6)
    torch.testing.assert_close(q_got, q_ref, atol=6.25e-2, rtol=1.6e-2)
    torch.testing.assert_close(k_got, k_ref, atol=6.25e-2, rtol=1.6e-2)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_guards_and_wrapper_integration():
    dev = torch.device("npu:0")
    q0, k0, wqt, wqhw, wkt, wkhw, cos_sin = _make_inputs(32, 32, 8, 128, dev, hf_bf16=False)
    assert can_use_fused_qk_norm_3drope_npu(q0, k0, wqt, wqhw, wkt, wkhw, *cos_sin)

    # hf_generation_bf16=True rejects FP32 cos/sin to avoid silent cast mismatch.
    assert not can_use_fused_qk_norm_3drope_npu(q0, k0, wqt, wqhw, wkt, wkhw, *cos_sin, hf_generation_bf16=True)

    with torch.enable_grad():
        assert can_use_fused_qk_norm_3drope_npu(q0, k0, wqt, wqhw, wkt, wkhw, *cos_sin)
        assert not can_use_fused_qk_norm_3drope_npu(q0.clone().requires_grad_(True), k0, wqt, wqhw, wkt, wkhw, *cos_sin)

    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert not can_use_fused_qk_norm_3drope_npu(q0, k0, wqt, wqhw, wkt, wkhw, *cos_sin)
        assert not try_fused_qk_norm_3drope(q0, k0, wqt, wqhw, wkt, wkhw, *cos_sin)

    with mock.patch.object(npu_mod, "_get_current_dispatch_mode", return_value=object()):
        assert not can_use_fused_qk_norm_3drope_npu(q0, k0, wqt, wqhw, wkt, wkhw, *cos_sin)

    with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not can_use_fused_qk_norm_3drope_npu(q0, k0, wqt, wqhw, wkt, wkhw, *cos_sin)

    npu_mod._has_npu_triton_backend.cache_clear()
    try:
        with mock.patch.object(
            npu_mod.triton.runtime.driver.active,
            "get_current_target",
            return_value=types.SimpleNamespace(backend="cuda"),
        ):
            assert not can_use_fused_qk_norm_3drope_npu(q0, k0, wqt, wqhw, wkt, wkhw, *cos_sin)
            assert not try_fused_qk_norm_3drope(q0, k0, wqt, wqhw, wkt, wkhw, *cos_sin)
    finally:
        npu_mod._has_npu_triton_backend.cache_clear()

    # Non-contiguous Q, mismatched seq, unsupported head_dim rejected.
    assert not can_use_fused_qk_norm_3drope_npu(q0.transpose(0, 1), k0, wqt, wqhw, wkt, wkhw, *cos_sin)
    assert not can_use_fused_qk_norm_3drope_npu(q0, k0[:-1].contiguous(), wqt, wqhw, wkt, wkhw, *cos_sin)

    # try_fused_qk_norm_3drope_from_norms checks sensitive_layer_dtype & eps matching.
    n_qt, n_qhw = _FakeQwenNorm(wqt, eps=1e-6), _FakeQwenNorm(wqhw, eps=1e-6)
    n_kt, n_khw = _FakeQwenNorm(wkt, eps=1e-6), _FakeQwenNorm(wkhw, eps=1e-6)
    q_n, k_n = q0.clone(), k0.clone()
    assert try_fused_qk_norm_3drope_from_norms(q_n, k_n, n_qt, n_qhw, n_kt, n_khw, cos_sin)
    q_ref, k_ref = _eager_neopp_qk_norm_rope(q0, k0, wqt, wqhw, wkt, wkhw, cos_sin)
    torch.testing.assert_close(q_n, q_ref, atol=6.25e-2, rtol=1.6e-2)
    torch.testing.assert_close(k_n, k_ref, atol=6.25e-2, rtol=1.6e-2)

    assert not try_fused_qk_norm_3drope_from_norms(q0.clone(), k0.clone(), _FakeQwenNorm(wqt, sensitive_dtype=torch.float32), n_qhw, n_kt, n_khw, cos_sin)
    assert not try_fused_qk_norm_3drope_from_norms(q0.clone(), k0.clone(), _FakeQwenNorm(wqt, eps=1e-5), n_qhw, n_kt, n_khw, cos_sin)

    # Verify strided cos/sin views (stride(0) != width) and nn.Parameter weights.
    strided_cos_sin = tuple(torch.cat([t, t], dim=-1)[..., : t.shape[-1]] for t in cos_sin)
    wqt_p = torch.nn.Parameter(wqt.clone(), requires_grad=False)
    q_s, k_s = q0.clone(), k0.clone()
    assert try_fused_qk_norm_3drope(q_s, k_s, wqt_p, wqhw, wkt, wkhw, *strided_cos_sin, eps=1e-6)
    torch.testing.assert_close(q_s, q_ref, atol=6.25e-2, rtol=1.6e-2)
    torch.testing.assert_close(k_s, k_ref, atol=6.25e-2, rtol=1.6e-2)

    # RMSWeightFusedQKNorm3DRope integration: uses NPU kernel when eager (both standard and hf_generation_bf16)
    # and falls back cleanly on compile / CPU.
    from lightx2v.common.ops.norm.rms_norm_weight import RMSWeightFusedQKNorm3DRope

    orig = global_var.PLATFORM
    try:
        global_var.PLATFORM = "ascend_npu"
        mod = RMSWeightFusedQKNorm3DRope("qt", "qhw", "kt", "khw", eps=1e-6, hf_generation_bf16=False)
        mod.load({"qt": wqt, "qhw": wqhw, "kt": wkt, "khw": wkhw})

        q1, k1 = q0.clone(), k0.clone()
        with mock.patch.object(npu_mod, "_launch_fused_qk_norm_3drope_npu", wraps=npu_mod._launch_fused_qk_norm_3drope_npu) as spy:
            mod.apply(q1, k1, cos_sin)
            assert spy.call_count == 1
        torch.testing.assert_close(q1, q_ref, atol=6.25e-2, rtol=1.6e-2)
        torch.testing.assert_close(k1, k_ref, atol=6.25e-2, rtol=1.6e-2)

        q2, k2 = q0.clone(), k0.clone()
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            mod.apply(q2, k2, cos_sin)
        assert torch.equal(q2, q_ref)
        assert torch.equal(k2, k_ref)

        # hf_generation_bf16=True wrapper path + CPU fallback.
        qh0, kh0, wqt_h, wqhw_h, wkt_h, wkhw_h, cs_h = _make_inputs(17, 32, 8, 128, dev, hf_bf16=True)
        qh_ref, kh_ref = _eager_neopp_qk_norm_rope(qh0, kh0, wqt_h, wqhw_h, wkt_h, wkhw_h, cs_h, hf_bf16=True)
        mod_hf = RMSWeightFusedQKNorm3DRope("qt", "qhw", "kt", "khw", eps=1e-6, hf_generation_bf16=True)
        mod_hf.load({"qt": wqt_h, "qhw": wqhw_h, "kt": wkt_h, "khw": wkhw_h})
        qh1, kh1 = qh0.clone(), kh0.clone()
        with mock.patch.object(npu_mod, "_launch_fused_qk_norm_3drope_npu", wraps=npu_mod._launch_fused_qk_norm_3drope_npu) as spy_hf:
            mod_hf.apply(qh1, kh1, cs_h)
            assert spy_hf.call_count == 1
        torch.testing.assert_close(qh1, qh_ref, atol=6.25e-2, rtol=1.6e-2)
        torch.testing.assert_close(kh1, kh_ref, atol=6.25e-2, rtol=1.6e-2)

        # CPU fallback on RMSWeightFusedQKNorm3DRope.apply must not hit CUDA kernel.
        qc, kc, wqtc, wqhwc, wktc, wkhwc, csc = _make_inputs(4, 8, 2, 128, torch.device("cpu"), hf_bf16=False)
        qc_ref, kc_ref = _eager_neopp_qk_norm_rope(qc, kc, wqtc, wqhwc, wktc, wkhwc, csc, hf_bf16=False)
        mod_cpu = RMSWeightFusedQKNorm3DRope("qt", "qhw", "kt", "khw", eps=1e-6, hf_generation_bf16=False)
        mod_cpu.load({"qt": wqtc, "qhw": wqhwc, "kt": wktc, "khw": wkhwc})
        mod_cpu.apply(qc, kc, csc)
        assert torch.equal(qc, qc_ref)
        assert torch.equal(kc, kc_ref)
    finally:
        global_var.PLATFORM = orig
