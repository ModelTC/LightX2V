"""Tests for Ascend NPU FLUX.2 DiT Triton kernels and platform boundary."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

from lightx2v_platform.ops.norm import get_flux2_dit_backend
from lightx2v_platform.ops.norm.ascend_npu import flux2_dit_triton as f2_triton

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


class _DummyLNWeight:
    def __init__(self, eps=1e-5, weight=None, bias=None):
        self.eps = eps
        self.weight = weight
        self.bias = bias
        self.has_lora_branch = False
        self.has_diff = False

    def apply(self, x):
        return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


def test_platform_boundary_no_npu_refs_in_flux2_and_no_lightx2v_imports_in_platform():
    repo_root = Path(__file__).resolve().parents[2]
    flux2_infer = repo_root / "lightx2v" / "models" / "networks" / "flux2" / "infer" / "transformer_infer.py"
    platform_kernel = repo_root / "lightx2v_platform" / "ops" / "norm" / "ascend_npu" / "flux2_dit_triton.py"
    platform_init = repo_root / "lightx2v_platform" / "ops" / "norm" / "__init__.py"

    # Side 1: no Ascend/NPU tokens in shared lightx2v/models/networks/flux2/infer/transformer_infer.py
    src = flux2_infer.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = re.compile(r"\b(npu|ascend|torch_npu|acl)\b", re.IGNORECASE)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", "") or ""
            assert not forbidden.search(mod), f"Forbidden platform import in flux2: {mod}"
            for alias in node.names:
                assert not forbidden.search(alias.name), f"Forbidden import alias in flux2: {alias.name}"
        elif isinstance(node, ast.Name):
            assert not forbidden.search(node.id), f"Forbidden identifier in flux2: {node.id}"
        elif isinstance(node, ast.Attribute):
            assert not forbidden.search(node.attr), f"Forbidden attr in flux2: {node.attr}"

    # Side 2: zero lightx2v.* imports inside lightx2v_platform/ops/norm/
    for p in (platform_kernel, platform_init):
        ptree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(ptree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("lightx2v."), f"Circular import in {p.name}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("lightx2v.") and mod != "lightx2v", f"Circular import in {p.name}: {mod}"


def test_non_npu_cpu_guards_and_dispatch_isolation():
    from lightx2v_platform.base import global_var

    x = torch.randn(32, 64, dtype=torch.bfloat16)
    sc = torch.randn(1, 1, 64, dtype=torch.bfloat16)
    sh = torch.randn(1, 1, 64, dtype=torch.bfloat16)
    assert not f2_triton.can_use_flux2_swiglu(x)
    assert not f2_triton.can_use_flux2_swiglu_cat(x, x)
    assert not f2_triton.can_use_flux2_layernorm_modulate(x, sc, sh, min_rows=1)
    assert not f2_triton.can_use_flux2_gated_residual_layernorm_modulate(x, x, sc, sc, sh, min_rows=1)
    assert f2_triton.try_fused_swiglu(x) is None
    assert f2_triton.try_fused_swiglu_cat(x, x) is None
    assert f2_triton.try_fused_layernorm_modulate(_DummyLNWeight(), x, sc, sh) is None
    assert f2_triton.try_fused_gated_residual_layernorm_modulate(_DummyLNWeight(), x, x, sc, sc, sh) is None

    with mock.patch.object(global_var, "PLATFORM", "cuda"):
        assert get_flux2_dit_backend() is None


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@pytest.mark.parametrize(
    "rows,half_n,dtype,strided",
    [
        (128, 3072, torch.bfloat16, False),
        (256, 18432, torch.bfloat16, False),
        (256, 18432, torch.bfloat16, True),
        (256, 18432, torch.float16, True),
        (64, 1536, torch.float32, False),
        (1, 2048, torch.bfloat16, False),
    ],
)
@torch.inference_mode()
def test_flux2_swiglu_npu_bitexact_parity(rows, half_n, dtype, strided):
    torch.manual_seed(42)
    device = torch.device("npu")
    if strided:
        # Mimic Flux2 single-stream torch.split(hidden_states_proj, [3*inner, 2*mlp], dim=-1)
        proj = torch.randn(rows, 18432 + 2 * half_n, device=device, dtype=dtype)
        _, x = torch.split(proj, [18432, 2 * half_n], dim=-1)
        assert not x.is_contiguous()
    else:
        x = torch.randn(rows, 2 * half_n, device=device, dtype=dtype)
    x1, x2 = x.chunk(2, dim=-1)
    ref = F.silu(x1) * x2
    out = f2_triton.flux2_swiglu(x)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    if dtype == torch.float32:
        torch.testing.assert_close(out.cpu(), ref.cpu(), atol=1e-5, rtol=1e-5)
    else:
        assert torch.equal(out.cpu(), ref.cpu())


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@pytest.mark.parametrize(
    "rows,d_attn,d_mlp,dtype",
    [
        (128, 6144, 18432, torch.bfloat16),
        (128, 6144, 18432, torch.float16),
        (64, 3072, 9216, torch.bfloat16),
        (32, 1536, 4096, torch.float32),
        (1, 6144, 18432, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_flux2_swiglu_cat_npu_bitexact_parity(rows, d_attn, d_mlp, dtype):
    torch.manual_seed(43)
    device = torch.device("npu")
    proj = torch.randn(rows, 3 * d_attn + 2 * d_mlp, device=device, dtype=dtype)
    _, mlp_hidden = torch.split(proj, [3 * d_attn, 2 * d_mlp], dim=-1)
    attn_out = torch.randn(rows, d_attn, device=device, dtype=dtype)

    m1, m2 = mlp_hidden.chunk(2, dim=-1)
    ref = torch.cat([attn_out, F.silu(m1) * m2], dim=-1)
    out = f2_triton.flux2_swiglu_cat(attn_out, mlp_hidden)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    if dtype == torch.float32:
        torch.testing.assert_close(out.cpu(), ref.cpu(), atol=1e-5, rtol=1e-5)
    else:
        assert torch.equal(out.cpu(), ref.cpu())


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@pytest.mark.parametrize(
    "rows,dim,dtype,mod_shape",
    [
        (128, 6144, torch.bfloat16, (1, 1, 6144)),
        (128, 6144, torch.float16, (1, 1, 6144)),
        (64, 6144, torch.float32, (1, 6144)),
        (128, 3072, torch.bfloat16, (3072,)),
        (1, 6144, torch.bfloat16, (1, 1, 6144)),
    ],
)
@torch.inference_mode()
def test_flux2_lnmod_and_gresln_npu_parity(rows, dim, dtype, mod_shape):
    torch.manual_seed(44)
    device = torch.device("npu")
    x = torch.randn(rows, dim, device=device, dtype=dtype)
    upd = torch.randn(rows, dim, device=device, dtype=dtype)
    # Chunk view mimicking _split_double_modulation
    mod6 = torch.randn(1, 1, 6 * dim, device=device, dtype=dtype) * 0.1
    chunks = torch.chunk(mod6, 6, dim=-1)
    sh, sc, gt = [c.reshape(mod_shape) for c in chunks[:3]]

    # LNMod
    ref_ln = (F.layer_norm(x, (dim,), None, None, 1e-5) * (1 + sc) + sh).reshape(rows, dim)
    out_ln = f2_triton.flux2_layernorm_modulate(x, sc, sh, eps=1e-5, min_rows=1)
    atol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    rtol = atol
    torch.testing.assert_close(out_ln.cpu(), ref_ln.cpu(), atol=atol, rtol=rtol)

    # GResLNMod
    ref_res = (x + gt * upd).reshape(rows, dim)
    ref_gres_out = (F.layer_norm(ref_res, (dim,), None, None, 1e-5) * (1 + sc) + sh).reshape(rows, dim)
    out_res, out_norm = f2_triton.flux2_gated_residual_layernorm_modulate(x, upd, gt, sc, sh, eps=1e-5, min_rows=1)
    if dtype == torch.float32:
        torch.testing.assert_close(out_res.cpu(), ref_res.cpu(), atol=1e-5, rtol=1e-5)
    else:
        assert torch.equal(out_res.cpu(), ref_res.cpu())
    torch.testing.assert_close(out_norm.cpu(), ref_gres_out.cpu(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@torch.inference_mode()
def test_flux2_large_mean_welford_fp64_stability():
    torch.manual_seed(99)
    device = torch.device("npu")
    rows, dim = 64, 6144
    x = 1000.0 + 0.01 * torch.randn(rows, dim, device=device, dtype=torch.float32)
    sc = torch.randn(1, 1, dim, device=device, dtype=torch.float32) * 0.1
    sh = torch.randn(1, 1, dim, device=device, dtype=torch.float32) * 0.1

    x64 = x.cpu().double()
    m64 = x64.mean(dim=-1, keepdim=True)
    v64 = ((x64 - m64) ** 2).mean(dim=-1, keepdim=True)
    ref = ((x64 - m64) * torch.rsqrt(v64 + 1e-5) * (1.0 + sc.cpu().squeeze().double()) + sh.cpu().squeeze().double()).float()
    out = f2_triton.flux2_layernorm_modulate(x, sc, sh, eps=1e-5, min_rows=1)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.cpu(), ref, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@torch.inference_mode()
def test_flux2_gt_65535_rows():
    torch.manual_seed(7)
    device = torch.device("npu")
    rows, half_n = 70000, 128
    x = torch.randn(rows, 2 * half_n, device=device, dtype=torch.bfloat16)
    a, b = x.chunk(2, dim=-1)
    ref = F.silu(a) * b
    out = f2_triton.flux2_swiglu(x)
    assert torch.equal(out.cpu(), ref.cpu())


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
def test_flux2_guards_and_capture_isolation():
    device = torch.device("npu")
    x = torch.randn(16, 128, device=device, dtype=torch.bfloat16)
    sc = torch.randn(1, 1, 128, device=device, dtype=torch.bfloat16)
    sh = torch.randn(1, 1, 128, device=device, dtype=torch.bfloat16)

    # Lazy-negative view rejected
    assert not f2_triton.can_use_flux2_swiglu(torch._neg_view(x))
    assert not f2_triton.can_use_flux2_layernorm_modulate(torch._neg_view(x), sc, sh, min_rows=1)

    # Triton LNWeight, affine LNWeight, and mismatched sensitive_layer_dtype != infer_dtype rejected
    triton_ln = _DummyLNWeight()
    triton_ln._kernel = lambda *a, **kw: None
    assert f2_triton.try_fused_layernorm_modulate(triton_ln, x, sc, sh) is None
    affine_ln = _DummyLNWeight(weight=torch.ones(128, device=device, dtype=torch.bfloat16))
    assert f2_triton.try_fused_layernorm_modulate(affine_ln, x, sc, sh) is None
    mismatch_ln = _DummyLNWeight()
    mismatch_ln.infer_dtype = torch.bfloat16
    mismatch_ln.sensitive_layer_dtype = torch.float32
    x_fp32 = torch.randn(1024, 128, device=device, dtype=torch.float32)
    sc_fp32 = torch.randn(1, 1, 128, device=device, dtype=torch.float32)
    assert f2_triton.try_fused_layernorm_modulate(mismatch_ln, x_fp32, sc_fp32, sc_fp32) is None

    # Grad enabled + requires_grad rejected
    with torch.enable_grad():
        xg = x.detach().clone().requires_grad_(True)
        assert not f2_triton.can_use_flux2_swiglu(xg)
        assert not f2_triton.can_use_flux2_layernorm_modulate(xg, sc, sh, min_rows=1)

    # Non-plain NPU format (FRACTAL_NZ = 29) rejected
    with mock.patch.object(f2_triton.torch_npu, "get_npu_format", return_value=29):
        assert not f2_triton.can_use_flux2_swiglu(x)

    # Cross-device ACLGraph capture isolation (1-NPU safe)
    with torch.inference_mode():
        f2_triton._WARMED_SPECS.clear()
        f2_triton.flux2_swiglu(x)
        dev_idx = f2_triton._npu_device_index(x.device)
        warmed = list(f2_triton._WARMED_SPECS)
        assert len(warmed) == 1
        # Re-key warmed spec to dev_idx + 1 so real dev_idx is unwarmed
        f2_triton._WARMED_SPECS.clear()
        k = warmed[0]
        f2_triton._WARMED_SPECS.add((k[0], dev_idx + 1, *k[2:]))
        with mock.patch.object(f2_triton, "_is_stream_capturing", return_value=True):
            assert not f2_triton.can_use_flux2_swiglu(x)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@torch.inference_mode()
def test_flux2_transformer_infer_integration_double_and_single():
    from lightx2v.models.networks.flux2.infer.transformer_infer import Flux2TransformerInfer
    from lightx2v_platform.base import global_var

    torch.manual_seed(123)
    device = torch.device("npu")
    dtype = torch.bfloat16
    s_img, s_txt, dim, heads = 1024, 32, 64, 2
    head_dim = dim // heads
    mlp_inner = 128

    class _Id:
        def apply(self, t):
            return t

    class _Proj:
        def __init__(self, out_dim):
            self.w = torch.randn(dim, out_dim, device=device, dtype=dtype) * 0.05

        def apply(self, t):
            return t @ self.w

    class _ProjBack:
        def __init__(self, in_dim):
            self.w = torch.randn(in_dim, dim, device=device, dtype=dtype) * 0.05

        def apply(self, t):
            return t @ self.w

    class _Rope:
        def apply(self, q, k, emb, positions=None):
            return q, k

    class _Attn:
        def apply(self, q, k, v, **kw):
            return v.flatten(1)

    double_bw = SimpleNamespace(
        block_idx=0,
        block_type="double",
        norm1=_DummyLNWeight(eps=1e-5),
        norm1_context=_DummyLNWeight(eps=1e-5),
        norm2=_DummyLNWeight(eps=1e-5),
        norm2_context=_DummyLNWeight(eps=1e-5),
        to_q=_Id(),
        to_k=_Id(),
        to_v=_Id(),
        add_q_proj=_Id(),
        add_k_proj=_Id(),
        add_v_proj=_Id(),
        norm_q=_Id(),
        norm_k=_Id(),
        norm_added_q=_Id(),
        norm_added_k=_Id(),
        rope=_Rope(),
        calculate=_Attn(),
        to_out=_Id(),
        to_add_out=_Id(),
        ff_net_0=_Proj(2 * mlp_inner),
        ff_net_2=_ProjBack(mlp_inner),
        ff_context_net_0=_Proj(2 * mlp_inner),
        ff_context_net_2=_ProjBack(mlp_inner),
    )
    single_bw = SimpleNamespace(
        block_idx=0,
        block_type="single",
        norm=_DummyLNWeight(eps=1e-5),
        to_qkv_mlp_proj=_Proj(3 * dim + 2 * mlp_inner),
        norm_q=_Id(),
        norm_k=_Id(),
        rope=_Rope(),
        calculate=_Attn(),
        to_out=_ProjBack(dim + mlp_inner),
    )

    infer = Flux2TransformerInfer({"num_attention_heads": heads, "attention_head_dim": head_dim, "model_cls": "flux2"})
    pre = SimpleNamespace(image_rotary_emb=None, image_rotary_positions=None, valid_image_seq_len=s_img)
    h_img = torch.randn(s_img, dim, device=device, dtype=dtype)
    h_txt = torch.randn(s_txt, dim, device=device, dtype=dtype)
    mod_img = torch.randn(1, 6 * dim, device=device, dtype=dtype) * 0.1
    mod_txt = torch.randn(1, 6 * dim, device=device, dtype=dtype) * 0.1
    mod_s = torch.randn(1, 3 * dim, device=device, dtype=dtype) * 0.1

    # Eager baseline (backend disabled)
    with mock.patch.object(global_var, "PLATFORM", "cuda"):
        ref_txt, ref_img = infer.infer_double_stream_block(double_bw, h_img, h_txt, mod_img, mod_txt, pre)
        ref_single = infer.infer_single_stream_block(single_bw, torch.cat([h_txt, h_img], dim=0), None, mod_s, pre, num_txt_tokens=s_txt)

    # Fused Ascend NPU path
    hits = {"ln": 0, "gres": 0, "swiglu": 0, "swiglu_cat": 0}
    orig_ln = f2_triton._launch_flux2_layernorm_modulate
    orig_gres = f2_triton._launch_flux2_gated_residual_layernorm_modulate
    orig_sw = f2_triton._launch_flux2_swiglu
    orig_swc = f2_triton._launch_flux2_swiglu_cat

    def _spy_ln(*a, **kw):
        hits["ln"] += 1
        return orig_ln(*a, **kw)

    def _spy_gres(*a, **kw):
        hits["gres"] += 1
        return orig_gres(*a, **kw)

    def _spy_sw(*a, **kw):
        hits["swiglu"] += 1
        return orig_sw(*a, **kw)

    def _spy_swc(*a, **kw):
        hits["swiglu_cat"] += 1
        return orig_swc(*a, **kw)

    with (
        mock.patch.object(global_var, "PLATFORM", "ascend_npu"),
        mock.patch.object(f2_triton, "_launch_flux2_layernorm_modulate", side_effect=_spy_ln),
        mock.patch.object(f2_triton, "_launch_flux2_gated_residual_layernorm_modulate", side_effect=_spy_gres),
        mock.patch.object(f2_triton, "_launch_flux2_swiglu", side_effect=_spy_sw),
        mock.patch.object(f2_triton, "_launch_flux2_swiglu_cat", side_effect=_spy_swc),
        mock.patch.object(f2_triton, "_A2_MIN_GRES_ROWS", 1024),
    ):
        out_txt, out_img = infer.infer_double_stream_block(double_bw, h_img, h_txt, mod_img, mod_txt, pre)
        assert hits["ln"] == 1  # s_img=1024 hits; s_txt=32 stays eager
        assert hits["gres"] == 1
        assert hits["swiglu"] == 2
        torch.testing.assert_close(out_img.cpu(), ref_img.cpu(), atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(out_txt.cpu(), ref_txt.cpu(), atol=3e-2, rtol=3e-2)

        # Hooked decisive block must bypass GResLNMod so img_attn_hook observes exact gated_img_attn
        hooked = []
        infer.infer_double_stream_block(double_bw, h_img, h_txt, mod_img, mod_txt, pre, img_attn_hook=lambda t: hooked.append(t.shape))
        assert len(hooked) == 1
        assert hits["gres"] == 1  # did not increment

        # Single-stream block hits LNMod + SwiGLU+Cat
        out_single = infer.infer_single_stream_block(single_bw, torch.cat([h_txt, h_img], dim=0), None, mod_s, pre, num_txt_tokens=s_txt)
        assert hits["ln"] == 3  # +1 hooked double +1 single
        assert hits["swiglu_cat"] == 1
        torch.testing.assert_close(out_single.cpu(), ref_single.cpu(), atol=3e-2, rtol=3e-2)
