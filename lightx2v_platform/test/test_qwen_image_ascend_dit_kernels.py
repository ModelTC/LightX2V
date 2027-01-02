# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU Triton tests for Qwen-Image DiT QK RMSNorm+RoPE and LNMod select01."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from lightx2v_platform.ops.norm.ascend_npu import qwen_image_dit_triton as qwen_triton

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_interleaved_freqs(seq_len: int, device: torch.device):
    angles = torch.randn(seq_len, 64, device=device, dtype=torch.float32)
    return angles.cos().contiguous(), angles.sin().contiguous()


def _eager_rms_norm_interleaved_rope(q, k, wq, wk, cos, sin, eps=1e-6):
    def _norm(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w

    def _rope(x):
        xf = x.float()
        x0, x1 = xf[..., 0::2], xf[..., 1::2]
        c = cos.unsqueeze(-2)
        s = sin.unsqueeze(-2)
        out = torch.empty_like(xf)
        out[..., 0::2] = x0 * c - x1 * s
        out[..., 1::2] = x0 * s + x1 * c
        return out.to(x.dtype)

    return _rope(_norm(q, wq)), _rope(_norm(k, wk))


def _eager_ln_mod_select01(x, mod_params, index, eps=1e-6):
    normed = F.layer_norm(x, (x.shape[-1],), None, None, eps)
    shift, scale, gate = mod_params.chunk(3, dim=-1)
    s0, s1 = shift[:1], shift[1:]
    sc0, sc1 = scale[:1], scale[1:]
    g0, g1 = gate[:1], gate[1:]
    idx = index.reshape(1, -1)
    mask = (idx == 0).unsqueeze(-1)
    sh = torch.where(mask, s0.unsqueeze(1), s1.unsqueeze(1))
    sc = torch.where(mask, sc0.unsqueeze(1), sc1.unsqueeze(1))
    gt = torch.where(mask, g0.unsqueeze(1), g1.unsqueeze(1))
    out = (normed.unsqueeze(0) * (1 + sc) + sh).squeeze(0)
    return out, gt.squeeze(0)


def test_platform_boundary_no_npu_refs_in_qwen_image_and_no_lightx2v_imports_in_platform():
    qwen_infer = _REPO_ROOT / "lightx2v/models/networks/qwen_image/infer/transformer_infer.py"
    forbidden = re.compile(r"\b(npu|ascend|torch_npu|acl)\b", re.IGNORECASE)
    for node in ast.walk(ast.parse(qwen_infer.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Name):
            assert not forbidden.search(node.id), f"NPU reference {node.id!r} leaked into transformer_infer.py"
        elif isinstance(node, ast.Attribute):
            assert not forbidden.search(node.attr), f"NPU attribute {node.attr!r} leaked into transformer_infer.py"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not forbidden.search(node.value), f"NPU string {node.value!r} leaked into transformer_infer.py"

    for rel in (
        "lightx2v_platform/ops/norm/ascend_npu/qwen_image_dit_triton.py",
        "lightx2v_platform/ops/norm/__init__.py",
    ):
        for node in ast.walk(ast.parse((_REPO_ROOT / rel).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("lightx2v."), f"Forbidden lightx2v import: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("lightx2v."), f"Forbidden lightx2v import: {node.module}"


def test_non_npu_cpu_guards_and_dispatch_isolation():
    from lightx2v_platform.base import global_var
    from lightx2v_platform.ops.norm import get_qwen_image_dit_backend

    q = torch.randn(32, 4, 128, dtype=torch.bfloat16)
    w = torch.randn(128, dtype=torch.bfloat16)
    cos, sin = _make_interleaved_freqs(32, torch.device("cpu"))
    assert not qwen_triton.can_use_qwen_image_qk_rmsnorm_rope(q, q, w, w, (cos, sin))

    x = torch.randn(32, 3072, dtype=torch.bfloat16)
    v = torch.randn(3072, dtype=torch.bfloat16)
    idx = torch.zeros(1, 32, dtype=torch.int64)
    assert not qwen_triton.can_use_qwen_image_layernorm_modulate_select01(x, v, v, v, v, v, v, idx, min_rows=1)

    with mock.patch.object(global_var, "PLATFORM", "cuda"):
        assert get_qwen_image_dit_backend() is None


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@pytest.mark.parametrize(
    "seq_len,heads,dtype,concat_freqs",
    [
        (1, 24, torch.bfloat16, False),
        (32, 1, torch.bfloat16, False),
        (32, 2, torch.bfloat16, False),
        (32, 3, torch.bfloat16, False),
        (64, 4, torch.float16, False),
        (128, 8, torch.bfloat16, True),
        (256, 24, torch.bfloat16, False),
        (256, 24, torch.float16, False),
        (96, 12, torch.bfloat16, False),
    ],
)
@torch.inference_mode()
def test_qwen_image_qk_rmsnorm_rope_npu_parity(seq_len, heads, dtype, concat_freqs):
    torch.manual_seed(42)
    device = torch.device("npu")
    q = torch.randn(seq_len, heads, 128, device=device, dtype=dtype)
    k = torch.randn(seq_len, heads, 128, device=device, dtype=dtype)
    wq = torch.randn(128, device=device, dtype=dtype)
    wk = torch.randn(128, device=device, dtype=dtype)
    cos, sin = _make_interleaved_freqs(seq_len, device)
    freqs = torch.cat((cos, sin), dim=-1).contiguous() if concat_freqs else (cos, sin)

    ref_q, ref_k = _eager_rms_norm_interleaved_rope(q, k, wq, wk, cos, sin, eps=1e-6)
    out_q, out_k = qwen_triton.qwen_image_qk_rmsnorm_rope(q, k, wq, wk, freqs, eps=1e-6)
    atol = 3e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out_q.cpu(), ref_q.cpu(), atol=atol, rtol=rtol)
    torch.testing.assert_close(out_k.cpu(), ref_k.cpu(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@pytest.mark.parametrize(
    "rows,dim,dtype,idx_dtype",
    [
        (1, 3072, torch.bfloat16, torch.int64),
        (128, 3072, torch.bfloat16, torch.int64),
        (128, 3072, torch.float16, torch.int32),
        (64, 3072, torch.float32, torch.bool),
        (33, 1536, torch.bfloat16, torch.int8),
    ],
)
@torch.inference_mode()
def test_qwen_image_lnmod_select01_npu_parity(rows, dim, dtype, idx_dtype):
    torch.manual_seed(43)
    device = torch.device("npu")
    x = torch.randn(rows, dim, device=device, dtype=dtype)
    mod_params = torch.randn(2, 3 * dim, device=device, dtype=dtype) * 0.1
    if idx_dtype == torch.bool:
        index = torch.randint(0, 2, (1, rows), device=device).bool()
    else:
        low = -1 if idx_dtype.is_signed else 0
        raw = torch.randint(low, 3, (1, rows), device=device)
        index = raw.to(idx_dtype)

    ref_out, ref_gate = _eager_ln_mod_select01(x, mod_params, index, eps=1e-6)
    shift, scale, gate = mod_params.chunk(3, dim=-1)
    out, gate_out = qwen_triton.qwen_image_layernorm_modulate_select01(x, shift[0], scale[0], gate[0], shift[1], scale[1], gate[1], index, eps=1e-6, min_rows=1)
    assert torch.equal(gate_out.cpu(), ref_gate.cpu())
    atol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    rtol = atol
    torch.testing.assert_close(out.cpu(), ref_out.cpu(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@torch.inference_mode()
def test_qwen_image_lnmod_select01_large_mean_fp64_stability():
    torch.manual_seed(99)
    device = torch.device("npu")
    x = (1000.0 + 0.01 * torch.randn(64, 3072, device=device, dtype=torch.float32)).to(torch.bfloat16)
    mod_params = torch.randn(2, 3 * 3072, device=device, dtype=torch.bfloat16) * 0.1
    index = torch.randint(0, 2, (1, 64), device=device, dtype=torch.int64)
    shift, scale, gate = mod_params.chunk(3, dim=-1)

    x64 = x.cpu().double()
    m64 = x64.mean(dim=-1, keepdim=True)
    v64 = ((x64 - m64) ** 2).mean(dim=-1, keepdim=True)
    n64 = ((x64 - m64) * torch.rsqrt(v64 + 1e-6)).to(torch.bfloat16).double()
    mask = index.cpu().reshape(-1, 1) == 0
    sc64 = torch.where(mask, scale[0].cpu().double(), scale[1].cpu().double())
    sh64 = torch.where(mask, shift[0].cpu().double(), shift[1].cpu().double())
    ref = (n64 * (1.0 + sc64) + sh64).to(torch.bfloat16)

    out, _ = qwen_triton.qwen_image_layernorm_modulate_select01(x, shift[0], scale[0], gate[0], shift[1], scale[1], gate[1], index, eps=1e-6, min_rows=1)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.cpu(), ref, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
def test_qwen_image_guards_and_capture_isolation():
    device = torch.device("npu")
    q = torch.randn(32, 4, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(128, device=device, dtype=torch.bfloat16)
    cos, sin = _make_interleaved_freqs(32, device)
    x = torch.randn(32, 3072, device=device, dtype=torch.bfloat16)
    mod_params = torch.randn(2, 3 * 3072, device=device, dtype=torch.bfloat16) * 0.1
    sh, sc, gt = mod_params.chunk(3, dim=-1)
    idx = torch.zeros(1, 32, device=device, dtype=torch.int64)

    assert not qwen_triton.can_use_qwen_image_qk_rmsnorm_rope(torch._neg_view(q), q, w, w, (cos, sin))
    assert not qwen_triton.can_use_qwen_image_qk_rmsnorm_rope(q, q, w, w, (cos.unsqueeze(0), sin.unsqueeze(0)))
    assert not qwen_triton.can_use_qwen_image_qk_rmsnorm_rope(q, q, w, w, (cos, sin), eps=float("nan"))
    assert not qwen_triton.can_use_qwen_image_layernorm_modulate_select01(torch._neg_view(x), sh[0], sc[0], gt[0], sh[1], sc[1], gt[1], idx, min_rows=1)
    assert not qwen_triton.can_use_qwen_image_layernorm_modulate_select01(x, sh[0], sc[0], gt[0], sh[1], sc[1], gt[1], idx, eps=float("inf"), min_rows=1)

    with torch.enable_grad():
        qg = q.detach().clone().requires_grad_(True)
        xg = x.detach().clone().requires_grad_(True)
        assert not qwen_triton.can_use_qwen_image_qk_rmsnorm_rope(qg, q, w, w, (cos, sin))
        assert not qwen_triton.can_use_qwen_image_layernorm_modulate_select01(xg, sh[0], sc[0], gt[0], sh[1], sc[1], gt[1], idx, min_rows=1)

    with mock.patch.object(qwen_triton.torch_npu, "get_npu_format", return_value=29):
        assert not qwen_triton.can_use_qwen_image_qk_rmsnorm_rope(q, q, w, w, (cos, sin))
        assert not qwen_triton.can_use_qwen_image_layernorm_modulate_select01(x, sh[0], sc[0], gt[0], sh[1], sc[1], gt[1], idx, min_rows=1)

    saved_specs = set(qwen_triton._WARMED_SPECS)
    try:
        with torch.inference_mode():
            qwen_triton._WARMED_SPECS.clear()
            qwen_triton.qwen_image_qk_rmsnorm_rope(q, q, w, w, (cos, sin), eps=1e-6)
            qwen_triton.qwen_image_layernorm_modulate_select01(x, sh[0], sc[0], gt[0], sh[1], sc[1], gt[1], idx, eps=1e-6, min_rows=1)
            dev_idx = qwen_triton._npu_device_index(q.device)
            warmed = list(qwen_triton._WARMED_SPECS)
            assert len(warmed) == 2
            qwen_triton._WARMED_SPECS.clear()
            for spec_key in warmed:
                qwen_triton._WARMED_SPECS.add((spec_key[0], dev_idx + 1, *spec_key[2:]))
            with mock.patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
                assert not qwen_triton.can_use_qwen_image_qk_rmsnorm_rope(q, q, w, w, (cos, sin))
                assert not qwen_triton.can_use_qwen_image_layernorm_modulate_select01(x, sh[0], sc[0], gt[0], sh[1], sc[1], gt[1], idx, min_rows=1)
    finally:
        qwen_triton._WARMED_SPECS.clear()
        qwen_triton._WARMED_SPECS.update(saved_specs)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@torch.inference_mode()
def test_qwen_image_transformer_infer_integration():
    from lightx2v.common.ops.rope.torch_rope import TorchRealRope
    from lightx2v.models.networks.qwen_image.infer.transformer_infer import QwenImageTransformerInfer
    from lightx2v_platform.base import global_var

    torch.manual_seed(123)
    device = torch.device("npu")
    dtype = torch.bfloat16
    s_img, s_txt, heads, head_dim = 1024, 64, 4, 128
    dim = heads * head_dim

    class LNWeight:
        def __init__(self, eps=1e-6):
            self.weight = None
            self.bias = None
            self.eps = eps
            self.sensitive_layer_dtype = dtype
            self.infer_dtype = dtype

        def apply(self, t):
            return F.layer_norm(t, (t.shape[-1],), None, None, self.eps)

    class RMSWeight:
        def __init__(self, w, eps=1e-6):
            self.weight = w
            self.eps = eps
            self.sensitive_layer_dtype = dtype
            self.infer_dtype = dtype

        def apply(self, t):
            xf = t.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(t.dtype) * self.weight

    class _Id:
        def apply(self, t):
            return t

    class _ModProj:
        def __init__(self, out_val):
            self.out_val = out_val

        def apply(self, t):
            return self.out_val

    rope = TorchRealRope(layout="interleaved", compute_dtype=torch.float32)
    img_mod_out = torch.randn(2, 6 * dim, device=device, dtype=dtype) * 0.1
    txt_mod_out = torch.randn(1, 6 * dim, device=device, dtype=dtype) * 0.1
    img_phase = SimpleNamespace(
        heads=heads,
        img_mod=_ModProj(img_mod_out),
        img_norm1=LNWeight(),
        to_q=_Id(),
        to_k=_Id(),
        to_v=_Id(),
        norm_q=RMSWeight(torch.randn(head_dim, device=device, dtype=dtype)),
        norm_k=RMSWeight(torch.randn(head_dim, device=device, dtype=dtype)),
        rope=rope,
    )
    txt_phase = SimpleNamespace(
        heads=heads,
        txt_mod=_ModProj(txt_mod_out),
        txt_norm1=LNWeight(),
        add_q_proj=_Id(),
        add_k_proj=_Id(),
        add_v_proj=_Id(),
        norm_added_q=RMSWeight(torch.randn(head_dim, device=device, dtype=dtype)),
        norm_added_k=RMSWeight(torch.randn(head_dim, device=device, dtype=dtype)),
        rope=rope,
    )
    ffn_phase = SimpleNamespace(
        img_norm2=LNWeight(),
        img_mlp_0=_Id(),
        img_mlp_2=_Id(),
        txt_norm2=LNWeight(),
        txt_mlp_0=_Id(),
        txt_mlp_2=_Id(),
    )

    infer = QwenImageTransformerInfer({"modulate_type": "torch", "zero_cond_t": True})
    h_img = torch.randn(s_img, dim, device=device, dtype=dtype)
    h_txt = torch.randn(s_txt, dim, device=device, dtype=dtype)
    img_freqs = _make_interleaved_freqs(s_img, device)
    txt_freqs = _make_interleaved_freqs(s_txt, device)
    mod_idx = torch.randint(0, 2, (1, s_img), device=device, dtype=torch.int64)

    with mock.patch.object(global_var, "PLATFORM", "cuda"):
        rq_i, rk_i, rv_i, rg1_i, rmod2_i = infer.infer_img_qkv(img_phase, h_img, h_img[:2], img_freqs, None, mod_idx)
        rq_t, rk_t, rv_t, _, rg1_t, rmod2_t = infer.infer_txt_qkv(txt_phase, h_txt, h_txt[:1], txt_freqs, None)
        ref_txt_f, ref_img_f = infer.infer_ffn(ffn_phase, h_img, h_txt, rmod2_i, rmod2_t, mod_idx)

    hits = {"qk": 0, "ln_s01": 0}
    orig_qk = qwen_triton._launch_qwen_image_qk_rmsnorm_rope
    orig_ln = qwen_triton._launch_qwen_image_ln_mod_select01

    def _spy_qk(*a, **kw):
        hits["qk"] += 1
        return orig_qk(*a, **kw)

    def _spy_ln(*a, **kw):
        hits["ln_s01"] += 1
        return orig_ln(*a, **kw)

    with (
        mock.patch.object(global_var, "PLATFORM", "ascend_npu"),
        mock.patch.object(qwen_triton, "_launch_qwen_image_qk_rmsnorm_rope", side_effect=_spy_qk),
        mock.patch.object(qwen_triton, "_launch_qwen_image_ln_mod_select01", side_effect=_spy_ln),
    ):
        oq_i, ok_i, ov_i, og1_i, omod2_i = infer.infer_img_qkv(img_phase, h_img, h_img[:2], img_freqs, None, mod_idx)
        oq_t, ok_t, ov_t, _, og1_t, omod2_t = infer.infer_txt_qkv(txt_phase, h_txt, h_txt[:1], txt_freqs, None)
        out_txt_f, out_img_f = infer.infer_ffn(ffn_phase, h_img, h_txt, omod2_i, omod2_t, mod_idx)

        assert hits["qk"] == 2  # img_qkv + txt_qkv
        assert hits["ln_s01"] == 2  # img_norm1 + img_norm2 (txt_norm stays eager)
        assert torch.equal(og1_i.cpu(), rg1_i.cpu())
        torch.testing.assert_close(oq_i.cpu(), rq_i.cpu(), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(ok_i.cpu(), rk_i.cpu(), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(oq_t.cpu(), rq_t.cpu(), atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(ok_t.cpu(), rk_t.cpu(), atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(out_img_f.cpu(), ref_img_f.cpu(), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(out_txt_f.cpu(), ref_txt_f.cpu(), atol=1e-4, rtol=1e-4)

        # Verify modulate_index=None stays eager for LNMod (no select01 hit)
        img_phase.img_mod = _ModProj(img_mod_out[:1])
        infer.infer_img_qkv(img_phase, h_img, h_img[:1], img_freqs, None, None)
        assert hits["ln_s01"] == 2
        assert hits["qk"] == 3
