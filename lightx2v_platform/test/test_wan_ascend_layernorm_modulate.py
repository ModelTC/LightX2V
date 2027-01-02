"""Unit and integration tests for Ascend NPU Wan DiT fused LayerNorm + AdaLN modulation."""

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
    import torch_npu
except ImportError:
    torch_npu = None

from lightx2v_platform.ops.norm.ascend_npu import wan_layernorm_modulate_triton as wan_triton

_HAS_NPU = bool(torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available())
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _eager_wan_ln_mod(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    residual_update: torch.Tensor | None = None,
    eps: float = 1e-6,
    infer_dtype: torch.dtype,
    sensitive_layer_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_upd = x.clone()
    if residual_update is not None:
        x_upd.add_(residual_update)
    if sensitive_layer_dtype != infer_dtype:
        normed = F.layer_norm(x_upd.float(), (x_upd.shape[-1],), None, None, eps).to(infer_dtype)
        normed = normed.to(sensitive_layer_dtype)
    else:
        normed = F.layer_norm(x_upd, (x_upd.shape[-1],), None, None, eps)
    if scale.ndim == 4:
        num_frames = scale.shape[1]
        frame_seqlen = x_upd.shape[0] // num_frames
        sc = scale.squeeze(0).squeeze(1).repeat_interleave(frame_seqlen, dim=0)
        sh = shift.squeeze(0).squeeze(1).repeat_interleave(frame_seqlen, dim=0)
        out = normed * (1 + sc) + sh
    else:
        out = normed * (1 + scale.squeeze()) + shift.squeeze()
    if sensitive_layer_dtype != infer_dtype:
        out = out.to(infer_dtype)
    return out, x_upd


class _DummyLNWeight:
    """Minimal stand-in matching ``LNWeight``'s affine-free contract for unit testing."""

    def __init__(self, *, eps=1e-6, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16, weight=None, bias=None):
        self.eps = eps
        self.infer_dtype = infer_dtype
        self.sensitive_layer_dtype = sensitive_layer_dtype
        self.weight_name = "w" if weight is not None else None
        self.bias_name = "b" if bias is not None else None
        self.weight = weight
        self.bias = bias
        self.has_diff = False

    def _get_actual_weight(self):
        return self.weight

    def _get_actual_bias(self):
        return self.bias

    def apply(self, x):
        if self.sensitive_layer_dtype != self.infer_dtype:
            return F.layer_norm(x.float(), (x.shape[-1],), self.weight, self.bias, self.eps).to(self.infer_dtype)
        return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


# Ensure type(norm).__name__ == "LNWeight" matches production LNWeight.
_DummyLNWeight.__name__ = "LNWeight"


def test_platform_boundary_no_npu_refs_in_wan_infer_and_no_lightx2v_imports_in_platform():
    wan_infer_path = _REPO_ROOT / "lightx2v" / "models" / "networks" / "wan" / "infer" / "transformer_infer.py"
    source = wan_infer_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", "") or ""
            names = [a.name for a in node.names]
            for ident in [mod, *names]:
                assert not re.search(r"\b(npu|ascend|torch_npu)\b", ident, re.IGNORECASE), ident
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not re.search(r"\b(torch_npu|ascend_npu|npu)\b", node.value, re.IGNORECASE), node.value

    for plat_file in (
        _REPO_ROOT / "lightx2v_platform" / "ops" / "norm" / "__init__.py",
        _REPO_ROOT / "lightx2v_platform" / "ops" / "norm" / "ascend_npu" / "wan_layernorm_modulate_triton.py",
    ):
        ptree = ast.parse(plat_file.read_text(encoding="utf-8"))
        for node in ast.walk(ptree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("lightx2v.") and alias.name != "lightx2v", alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("lightx2v.") and node.module != "lightx2v", node.module


def test_non_npu_cpu_guards_and_dispatch_isolation():
    x = torch.randn(8, 5120, dtype=torch.bfloat16)
    sc = torch.randn(1, 1, 5120, dtype=torch.bfloat16)
    sh = torch.randn(1, 1, 5120, dtype=torch.bfloat16)
    assert not wan_triton.can_use_wan_layernorm_modulate(x, sc, sh)
    with pytest.raises(ValueError):
        wan_triton.wan_layernorm_modulate(x, sc, sh)

    from lightx2v_platform.base import global_var
    from lightx2v_platform.ops.norm import get_wan_layernorm_modulate_backend

    with mock.patch.object(global_var, "PLATFORM", None):
        assert get_wan_layernorm_modulate_backend() is None
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert get_wan_layernorm_modulate_backend() is None


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@pytest.mark.parametrize(
    "rows,dim,mod_kind,infer_dtype,sens_dtype",
    [
        (256, 5120, "global_3d", torch.bfloat16, torch.bfloat16),
        (256, 5120, "global_3d", torch.bfloat16, torch.float32),
        (256, 5120, "global_2d", torch.float16, torch.float16),
        (256, 5120, "global_1d", torch.float32, torch.float32),
        (256, 3072, "per_tok_s1d", torch.bfloat16, torch.bfloat16),
        (256, 3072, "per_tok_s1d", torch.bfloat16, torch.float32),
        (256, 3072, "per_tok_1sd", torch.float16, torch.float32),
        (256, 3072, "per_tok_2d", torch.bfloat16, torch.bfloat16),
        (256, 1536, "framewise_4d", torch.bfloat16, torch.bfloat16),
        (128, 768, "global_3d", torch.bfloat16, torch.float32),
    ],
)
@pytest.mark.parametrize("with_residual", [False, True])
@torch.inference_mode()
def test_wan_layernorm_modulate_npu_parity(rows, dim, mod_kind, infer_dtype, sens_dtype, with_residual):
    torch.manual_seed(42 + rows + dim)
    device = torch.device("npu")
    # Also exercise x in sensitive_layer_dtype (FP32) without residual (blocks 1..N-1 & head).
    x_dtypes = [infer_dtype]
    if sens_dtype != infer_dtype:
        x_dtypes.append(sens_dtype)
    for x_dtype in x_dtypes:
        x = torch.randn(rows, dim, device=device, dtype=x_dtype)
        upd = torch.randn(rows, dim, device=device, dtype=infer_dtype) if with_residual else None

        if mod_kind == "global_3d":
            sc = torch.randn(1, 1, dim, device=device, dtype=sens_dtype) * 0.2
            sh = torch.randn(1, 1, dim, device=device, dtype=sens_dtype) * 0.2
        elif mod_kind == "global_2d":
            sc = torch.randn(1, dim, device=device, dtype=sens_dtype) * 0.2
            sh = torch.randn(1, dim, device=device, dtype=sens_dtype) * 0.2
        elif mod_kind == "global_1d":
            sc = torch.randn(dim, device=device, dtype=sens_dtype) * 0.2
            sh = torch.randn(dim, device=device, dtype=sens_dtype) * 0.2
        elif mod_kind == "per_tok_s1d":
            sc = torch.randn(rows, 1, dim, device=device, dtype=sens_dtype) * 0.2
            sh = torch.randn(rows, 1, dim, device=device, dtype=sens_dtype) * 0.2
        elif mod_kind == "per_tok_1sd":
            sc = torch.randn(1, rows, dim, device=device, dtype=sens_dtype) * 0.2
            sh = torch.randn(1, rows, dim, device=device, dtype=sens_dtype) * 0.2
        elif mod_kind == "per_tok_2d":
            sc = torch.randn(rows, dim, device=device, dtype=sens_dtype) * 0.2
            sh = torch.randn(rows, dim, device=device, dtype=sens_dtype) * 0.2
        else:
            sc = torch.randn(1, 4, 1, dim, device=device, dtype=sens_dtype) * 0.2
            sh = torch.randn(1, 4, 1, dim, device=device, dtype=sens_dtype) * 0.2

        ref_out, ref_x = _eager_wan_ln_mod(x, sc, sh, residual_update=upd, eps=1e-6, infer_dtype=infer_dtype, sensitive_layer_dtype=sens_dtype)

        x_npu = x.clone()
        assert wan_triton.can_use_wan_layernorm_modulate(
            x_npu,
            sc,
            sh,
            residual_update=upd,
            eps=1e-6,
            infer_dtype=infer_dtype,
            sensitive_layer_dtype=sens_dtype,
        )
        out = wan_triton.wan_layernorm_modulate(
            x_npu,
            sc,
            sh,
            residual_update=upd,
            eps=1e-6,
            infer_dtype=infer_dtype,
            sensitive_layer_dtype=sens_dtype,
        )

        assert out.shape == ref_out.shape and out.dtype == infer_dtype
        assert torch.equal(x_npu.cpu(), ref_x.cpu())
        atol = 2e-2 if infer_dtype == torch.bfloat16 else (5e-3 if infer_dtype == torch.float16 else 1e-4)
        rtol = 2e-2 if infer_dtype == torch.bfloat16 else (5e-3 if infer_dtype == torch.float16 else 1e-4)
        torch.testing.assert_close(out.cpu(), ref_out.cpu(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@torch.inference_mode()
def test_wan_layernorm_modulate_large_mean_welford_stability():
    torch.manual_seed(99)
    device = torch.device("npu")
    rows, dim = 64, 5120
    x = 1000.0 + 0.01 * torch.randn(rows, dim, device=device, dtype=torch.float32)
    sc = torch.randn(1, 1, dim, device=device, dtype=torch.float32) * 0.1
    sh = torch.randn(1, 1, dim, device=device, dtype=torch.float32) * 0.1
    x_f64 = x.cpu().double()
    mean_f64 = x_f64.mean(dim=-1, keepdim=True)
    var_f64 = ((x_f64 - mean_f64) ** 2).mean(dim=-1, keepdim=True)
    norm_f64 = (x_f64 - mean_f64) * torch.rsqrt(var_f64 + 1e-6)
    ref_out = (norm_f64 * (1.0 + sc.cpu().squeeze().double()) + sh.cpu().squeeze().double()).to(torch.bfloat16)
    out = wan_triton.wan_layernorm_modulate(x, sc, sh, eps=1e-6, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.float32)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.cpu(), ref_out, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@torch.inference_mode()
def test_wan_layernorm_modulate_gt_65535_rows():
    torch.manual_seed(7)
    device = torch.device("npu")
    rows, dim = 70000, 1024
    x = torch.randn(rows, dim, device=device, dtype=torch.bfloat16)
    upd = torch.randn(rows, dim, device=device, dtype=torch.bfloat16)
    sc = torch.randn(1, 1, dim, device=device, dtype=torch.bfloat16) * 0.1
    sh = torch.randn(1, 1, dim, device=device, dtype=torch.bfloat16) * 0.1

    ref_out, ref_x = _eager_wan_ln_mod(x, sc, sh, residual_update=upd, eps=1e-6, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16)
    x_npu = x.clone()
    out = wan_triton.wan_layernorm_modulate(x_npu, sc, sh, residual_update=upd, eps=1e-6, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16)
    assert torch.equal(x_npu.cpu(), ref_x.cpu())
    torch.testing.assert_close(out.cpu(), ref_out.cpu(), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
def test_wan_layernorm_modulate_guards_and_capture_isolation():
    device = torch.device("npu")
    x = torch.randn(16, 3072, device=device, dtype=torch.bfloat16)
    upd = torch.randn(16, 3072, device=device, dtype=torch.bfloat16)
    sc = torch.randn(1, 1, 3072, device=device, dtype=torch.bfloat16)
    sh = torch.randn(1, 1, 3072, device=device, dtype=torch.bfloat16)

    # Reject lazy-negative view
    assert not wan_triton.can_use_wan_layernorm_modulate(torch._neg_view(x), sc, sh)
    assert not wan_triton.can_use_wan_layernorm_modulate(x, torch._neg_view(sc), sh)

    # Reject overlapping residual update with x (in-place race)
    assert not wan_triton.can_use_wan_layernorm_modulate(x, sc, sh, residual_update=x)

    # Reject autograd when grad is enabled
    x_grad = x.clone().requires_grad_(True)
    with torch.enable_grad():
        assert not wan_triton.can_use_wan_layernorm_modulate(x_grad, sc, sh)
    with torch.no_grad():
        assert wan_triton.can_use_wan_layernorm_modulate(x_grad, sc, sh)

    # Reject FRACTAL_NZ (format 29)
    with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not wan_triton.can_use_wan_layernorm_modulate(x, sc, sh)

    # Reject mismatched x.dtype when sensitive_layer_dtype == infer_dtype
    x_fp32 = x.float()
    assert not wan_triton.can_use_wan_layernorm_modulate(x_fp32, sc, sh, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16)

    # Reject Triton LNWeight (has _kernel attribute)
    ln_triton = _DummyLNWeight()
    ln_triton._kernel = lambda *a: a[0]
    assert wan_triton.try_fused_layernorm_modulate(ln_triton, x, sc, sh, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16) is None

    # Reject bad eps and mismatched norm affine/hooks
    assert not wan_triton.can_use_wan_layernorm_modulate(x, sc, sh, eps=0.0)
    assert not wan_triton.can_use_wan_layernorm_modulate(x, sc, sh, eps=float("nan"))

    ln_affine = _DummyLNWeight(weight=torch.ones(3072, device=device, dtype=torch.bfloat16))
    assert wan_triton.try_fused_layernorm_modulate(ln_affine, x, sc, sh, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16) is None

    ln_plain = _DummyLNWeight()
    ln_plain._forward_hooks = {0: lambda *a: None}
    assert wan_triton.try_fused_layernorm_modulate(ln_plain, x, sc, sh, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16) is None
    ln_plain._forward_hooks = {}

    handle = torch.nn.modules.module.register_module_forward_hook(lambda *a: None)
    try:
        assert wan_triton.try_fused_layernorm_modulate(ln_plain, x, sc, sh, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16) is None
    finally:
        handle.remove()

    # Cross-device ACLGraph capture isolation (safe on 1-NPU hosts)
    wan_triton._WARMED_SPECS.clear()
    with torch.inference_mode():
        wan_triton.wan_layernorm_modulate(x, sc, sh, residual_update=upd)
        assert len(wan_triton._WARMED_SPECS) == 1
        key = next(iter(wan_triton._WARMED_SPECS))
        with mock.patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
            assert wan_triton.can_use_wan_layernorm_modulate(x, sc, sh, residual_update=upd)
            wan_triton._WARMED_SPECS.clear()
            wan_triton._WARMED_SPECS.add((key[0] + 1, *key[1:]))
            assert not wan_triton.can_use_wan_layernorm_modulate(x, sc, sh, residual_update=upd)


@pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")
@torch.inference_mode()
def test_wan_transformer_infer_integration_non_blocks_and_ffn():
    from lightx2v.models.networks.wan.infer.transformer_infer import WanTransformerInfer
    from lightx2v_platform.base import global_var

    device = torch.device("npu")
    rows, dim = 64, 3072
    x = torch.randn(rows, dim, device=device, dtype=torch.bfloat16)
    attn_out = torch.randn(rows, dim, device=device, dtype=torch.bfloat16)
    sc = torch.randn(rows, 1, dim, device=device, dtype=torch.bfloat16) * 0.1
    sh = torch.randn(rows, 1, dim, device=device, dtype=torch.bfloat16) * 0.1

    norm2 = _DummyLNWeight(eps=1e-6, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16)
    captured = {}

    class _IdentityOp:
        def __init__(self, record=False):
            self._record = record

        def apply(self, t):
            if self._record:
                captured["ffn_in"] = t.clone()
            return t

    phase = SimpleNamespace(
        norm2=norm2,
        ffn_0=_IdentityOp(record=True),
        ffn_2=_IdentityOp(record=False),
    )
    infer = SimpleNamespace(
        infer_dtype=torch.bfloat16,
        sensitive_layer_dtype=torch.bfloat16,
        clean_cuda_cache=False,
        modulate_func=lambda t, scale, shift: t * (1 + scale.squeeze()) + shift.squeeze(),
        _use_mxfp8_quant_fuse=lambda: False,
        _can_use_mxfp8_modulate_quant=lambda *a, **kw: False,
    )

    ref_out, ref_x = _eager_wan_ln_mod(x, sc, sh, residual_update=attn_out, eps=1e-6, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16)

    x_fused = x.clone()
    hits = {"n": 0}
    orig_fn = wan_triton.wan_layernorm_modulate

    def _spy(*a, **kw):
        hits["n"] += 1
        return orig_fn(*a, **kw)

    with mock.patch.object(global_var, "PLATFORM", "ascend_npu"), mock.patch.object(wan_triton, "wan_layernorm_modulate", side_effect=_spy):
        WanTransformerInfer.infer_ffn(infer, phase, x_fused, attn_out, sh, sc)
        assert hits["n"] == 1
        assert torch.equal(x_fused.cpu(), ref_x.cpu())
        torch.testing.assert_close(captured["ffn_in"].cpu(), ref_out.cpu(), atol=2e-2, rtol=2e-2)

        # Verify clean_cuda_cache=True drops the fused activation before GELU / ffn_2 (no stale alias).
        import weakref

        norm2_ref = []
        gelu_alive = []

        class _Ffn0Weak:
            def apply(self, t):
                norm2_ref.append(weakref.ref(t))
                return t * 1.0

        class _Ffn2Check:
            def apply(self, t):
                gelu_alive.append(norm2_ref[0]() is not None)
                return t

        phase_clean = SimpleNamespace(norm2=norm2, ffn_0=_Ffn0Weak(), ffn_2=_Ffn2Check())
        infer_clean = SimpleNamespace(
            infer_dtype=torch.bfloat16,
            sensitive_layer_dtype=torch.bfloat16,
            clean_cuda_cache=True,
            modulate_func=infer.modulate_func,
            _use_mxfp8_quant_fuse=lambda: False,
            _can_use_mxfp8_modulate_quant=lambda *a, **kw: False,
        )
        WanTransformerInfer.infer_ffn(infer_clean, phase_clean, x.clone(), attn_out.clone(), sh, sc)
        assert gelu_alive == [False], "fused norm2_out alias was not released under clean_cuda_cache=True"

        # Also verify infer_non_blocks hits fused backend.
        head_captured = {}

        class _HeadOp:
            def apply(self, t):
                head_captured["head_in"] = t.clone()
                return t

        weights = SimpleNamespace(
            head_modulation=SimpleNamespace(tensor=torch.zeros(1, 2, dim, device=device, dtype=torch.bfloat16)),
            norm=_DummyLNWeight(eps=1e-6, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16),
            head=_HeadOp(),
        )
        e_in = torch.randn(1, dim, device=device, dtype=torch.bfloat16) * 0.1
        e_chunks = (weights.head_modulation.tensor + e_in.unsqueeze(1)).chunk(2, dim=1)
        ref_nb, _ = _eager_wan_ln_mod(x, e_chunks[1], e_chunks[0], eps=1e-6, infer_dtype=torch.bfloat16, sensitive_layer_dtype=torch.bfloat16)
        WanTransformerInfer.infer_non_blocks(infer, weights, x.clone(), e_in)
        assert hits["n"] == 3
        torch.testing.assert_close(head_captured["head_in"].cpu(), ref_nb.cpu(), atol=2e-2, rtol=2e-2)
