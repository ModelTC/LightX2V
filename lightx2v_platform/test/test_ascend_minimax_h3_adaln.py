"""Tests for Ascend NPU persistent 2-pass fused AdaLN backend (MiniMax-H3)."""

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
from lightx2v_platform.ops.norm import get_fused_adaln_backend
from lightx2v_platform.ops.norm.ascend_npu import adaln_triton as npu_mod
from lightx2v_platform.ops.norm.ascend_npu.adaln_triton import (
    can_use_fused_adaln_npu,
    fused_adaln,
    try_fused_adaln,
)

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


class _FakeNpuNorm:
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6, *, sensitive_dtype=None):
        self.weight = weight
        self.eps = eps
        self.infer_dtype = weight.dtype
        self.sensitive_layer_dtype = sensitive_dtype if sensitive_dtype is not None else weight.dtype

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if torch_npu is not None and hasattr(torch_npu, "npu_rms_norm"):
            return torch_npu.npu_rms_norm(x, self.weight, self.eps)[0]
        inv = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * inv * self.weight.float()).to(x.dtype)


class _FakeGetterNorm:
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        self._w = weight
        self.eps = eps

    def _get_actual_weight(self) -> torch.Tensor:
        return self._w


def _eager_adaln(norm, x, shift, scale, indices, branch=None, gate=None):
    if branch is not None:
        x = x + gate.index_select(0, indices) * branch
    normed = norm.apply(x)
    out = normed * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    return x, out


def test_platform_dispatch_and_cpu_rejection():
    orig = global_var.PLATFORM
    try:
        global_var.PLATFORM = "ascend_npu"
        backend = get_fused_adaln_backend()
        assert backend is npu_mod

        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert get_fused_adaln_backend() is None

        global_var.PLATFORM = "cuda"
        assert get_fused_adaln_backend() is None

        global_var.PLATFORM = None
        assert get_fused_adaln_backend() is None
    finally:
        global_var.PLATFORM = orig

    x = torch.randn(4, 128, dtype=torch.bfloat16)
    w = torch.randn(128, dtype=torch.bfloat16)
    s = torch.randn(2, 128, dtype=torch.bfloat16)
    idx = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    norm = _FakeNpuNorm(w)
    assert not can_use_fused_adaln_npu(norm, x, s, s, idx)
    assert try_fused_adaln(norm, x, s, s, idx) is None
    with pytest.raises(ValueError):
        fused_adaln(norm, x, s, s, idx)

    if npu_mod.triton is not None:
        npu_mod._has_npu_triton_backend.cache_clear()
        try:
            with mock.patch.object(
                npu_mod.triton.runtime.driver.active,
                "get_current_target",
                return_value=types.SimpleNamespace(backend="cuda"),
            ):
                assert not npu_mod._has_npu_triton_backend()
        finally:
            npu_mod._has_npu_triton_backend.cache_clear()


def test_two_sided_platform_boundary_ast():
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    # 1. lightx2v/ must contain zero NPU/Ascend references in touched MiniMax-H3 file.
    infer_path = repo_root / "lightx2v/models/networks/minimax_h3/infer/transformer_infer.py"
    src = infer_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    word_pat = re.compile(r"(?:^|[^a-z])(npu|ascend|torch_npu)(?:$|[^a-z])")
    for node in ast.walk(tree):
        tokens = []
        if isinstance(node, ast.Name):
            tokens.append(node.id)
        elif isinstance(node, ast.Attribute):
            tokens.append(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            tokens.append(node.value)
        for tok in tokens:
            normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tok).lower()
            assert not word_pat.search(normalized), f"Forbidden platform token {tok!r} in {infer_path}"

    # 2. lightx2v_platform/ops/norm/ must have zero imports from lightx2v.*
    for rel in (
        "lightx2v_platform/ops/norm/__init__.py",
        "lightx2v_platform/ops/norm/ascend_npu/adaln_triton.py",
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
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("has_branch", [False, True])
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("rows,width,table_rows", [(1, 128, 2), (17, 1536, 3), (65, 5376, 4), (256, 5376, 6)])
def test_fused_adaln_npu_parity_and_chunked_modulation(
    rows: int,
    width: int,
    table_rows: int,
    idx_dtype: torch.dtype,
    has_branch: bool,
    dtype: torch.dtype,
):
    dev = torch.device("npu:0")
    torch.manual_seed(42)

    x = torch.randn(rows, width, device=dev, dtype=dtype)
    w = torch.randn(width, device=dev, dtype=dtype)
    # Match MiniMaxH3TransformerInfer.infer_block: modulation.chunk(6, dim=-1) has stride(0) = 6 * width.
    modulation = torch.randn(table_rows, 6 * width, device=dev, dtype=dtype) * 0.2
    shift, scale, gate, _, _, _ = modulation.chunk(6, dim=-1)
    indices = torch.randint(0, table_rows, (rows,), device=dev, dtype=idx_dtype)
    branch = torch.randn(rows, width, device=dev, dtype=dtype) if has_branch else None
    gate_arg = gate if has_branch else None
    norm = _FakeNpuNorm(w, eps=1e-6)

    ref_res, ref_out = _eager_adaln(norm, x, shift, scale, indices, branch=branch, gate=gate_arg)
    got_res, got_out = fused_adaln(norm, x, shift, scale, indices, branch=branch, gate=gate_arg)

    # Residual is 100% bit-exact with eager indexed_affine(..., modulate=False).
    assert torch.equal(got_res, ref_res)
    if not has_branch:
        assert got_res is x

    # Norm+AdaLN matches eager npu_rms_norm within 1-2 ULP.
    atol = 1.25e-1 if dtype == torch.bfloat16 else 2.5e-2
    rtol = 2.0e-2 if dtype == torch.bfloat16 else 5.0e-3
    torch.testing.assert_close(got_out, ref_out, atol=atol, rtol=rtol)
    assert F.cosine_similarity(got_out.float().flatten(), ref_out.float().flatten(), dim=0) > 0.9999

    # Also verify _get_actual_weight() norm style works identically.
    got_res2, got_out2 = fused_adaln(_FakeGetterNorm(w, eps=1e-6), x, shift, scale, indices, branch=branch, gate=gate_arg)
    assert torch.equal(got_res2, got_res)
    assert torch.equal(got_out2, got_out)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_guards_compile_autograd_format_and_sensitive_dtype():
    dev = torch.device("npu:0")
    x = torch.randn(16, 5376, device=dev, dtype=torch.bfloat16)
    branch = torch.randn(16, 5376, device=dev, dtype=torch.bfloat16)
    w = torch.randn(5376, device=dev, dtype=torch.bfloat16)
    mod = torch.randn(4, 6 * 5376, device=dev, dtype=torch.bfloat16)
    shift, scale, gate, _, _, _ = mod.chunk(6, dim=-1)
    idx = torch.randint(0, 4, (16,), device=dev, dtype=torch.int64)
    norm = _FakeNpuNorm(w, eps=1e-6)

    assert can_use_fused_adaln_npu(norm, x, shift, scale, idx, branch=branch, gate=gate)

    # Mixed sensitive_layer_dtype != infer_dtype must fall back.
    norm_mixed = _FakeNpuNorm(w, eps=1e-6, sensitive_dtype=torch.float32)
    assert not can_use_fused_adaln_npu(norm_mixed, x, shift, scale, idx)

    with torch.enable_grad():
        assert can_use_fused_adaln_npu(norm, x, shift, scale, idx)
        assert not can_use_fused_adaln_npu(norm, x.clone().requires_grad_(True), shift, scale, idx)

    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert not can_use_fused_adaln_npu(norm, x, shift, scale, idx)
        assert try_fused_adaln(norm, x, shift, scale, idx) is None

    with mock.patch.object(npu_mod, "_get_current_dispatch_mode", return_value=object()):
        assert not can_use_fused_adaln_npu(norm, x, shift, scale, idx)

    with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not can_use_fused_adaln_npu(norm, x, shift, scale, idx)

    # Non-NPU Triton backend (e.g., CUDA/ROCm-only Triton on an Ascend host) must fall back cleanly.
    npu_mod._has_npu_triton_backend.cache_clear()
    try:
        with mock.patch.object(
            npu_mod.triton.runtime.driver.active,
            "get_current_target",
            return_value=types.SimpleNamespace(backend="cuda"),
        ):
            assert not npu_mod._has_npu_triton_backend()
            assert not can_use_fused_adaln_npu(norm, x, shift, scale, idx)
            assert try_fused_adaln(norm, x, shift, scale, idx) is None
    finally:
        npu_mod._has_npu_triton_backend.cache_clear()

    try:
        with mock.patch.object(
            npu_mod.triton.runtime.driver.active,
            "get_current_target",
            side_effect=RuntimeError("no active npu driver"),
        ):
            assert not npu_mod._has_npu_triton_backend()
            assert not can_use_fused_adaln_npu(norm, x, shift, scale, idx)
            assert try_fused_adaln(norm, x, shift, scale, idx) is None
    finally:
        npu_mod._has_npu_triton_backend.cache_clear()

    # Unsupported dtypes, missing gate, non-contiguous x, mismatched shapes rejected.
    assert not can_use_fused_adaln_npu(_FakeNpuNorm(w.float()), x.float(), shift.float(), scale.float(), idx)
    assert not can_use_fused_adaln_npu(norm, x, shift, scale, idx, branch=branch, gate=None)
    assert not can_use_fused_adaln_npu(norm, x.t(), shift, scale, idx)
    assert not can_use_fused_adaln_npu(norm, x, shift[:, :-1], scale[:, :-1], idx)
    assert not can_use_fused_adaln_npu(norm, x, shift, scale, idx[:-1])

    # Model-level _adaln dispatch uses platform backend when not compiling and falls back when compiling.
    from lightx2v.models.networks.minimax_h3.infer.transformer_infer import MiniMaxH3TransformerInfer

    stub = types.SimpleNamespace(
        _fused_adaln_backend=npu_mod,
        _modulated_norm=lambda n, h, sh, sc, i: n.apply(h) * (1.0 + sc.index_select(0, i)) + sh.index_select(0, i),
    )
    with mock.patch.object(npu_mod, "_launch_fused_adaln_npu", wraps=npu_mod._launch_fused_adaln_npu) as spy:
        r1, o1 = MiniMaxH3TransformerInfer._adaln(stub, norm, x, shift, scale, idx, branch=branch, gate=gate)
        assert spy.call_count == 1
        r_ref, o_ref = _eager_adaln(norm, x, shift, scale, idx, branch=branch, gate=gate)
        assert torch.equal(r1, r_ref)
        torch.testing.assert_close(o1, o_ref, atol=1.25e-1, rtol=2.0e-2)

    with (
        mock.patch.object(torch.compiler, "is_compiling", return_value=True),
        mock.patch.object(npu_mod, "try_fused_adaln", side_effect=AssertionError("must bypass during compile")),
    ):
        r2, o2 = MiniMaxH3TransformerInfer._adaln(stub, norm, x, shift, scale, idx)
        assert r2 is x
        _, o2_ref = _eager_adaln(norm, x, shift, scale, idx)
        assert torch.equal(o2, o2_ref)

    # Model-level _adaln also falls back cleanly to eager when Triton targets a non-NPU backend.
    npu_mod._has_npu_triton_backend.cache_clear()
    try:
        with (
            mock.patch.object(
                npu_mod.triton.runtime.driver.active,
                "get_current_target",
                return_value=types.SimpleNamespace(backend="cuda"),
            ),
            mock.patch.object(npu_mod, "_launch_fused_adaln_npu", side_effect=AssertionError("must not launch without NPU triton")),
        ):
            r3, o3 = MiniMaxH3TransformerInfer._adaln(stub, norm, x, shift, scale, idx, branch=branch, gate=gate)
            r3_ref, o3_ref = _eager_adaln(norm, x, shift, scale, idx, branch=branch, gate=gate)
            assert torch.equal(r3, r3_ref)
            assert torch.equal(o3, o3_ref)
    finally:
        npu_mod._has_npu_triton_backend.cache_clear()
