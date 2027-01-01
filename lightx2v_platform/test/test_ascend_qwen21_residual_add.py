"""Parity, boundary, and guard tests for Ascend NPU Qwen-Image-2.1 fused_residual_add."""

from __future__ import annotations

import ast
import pathlib
import re
import sys
from unittest import mock

import pytest
import torch

import lightx2v_platform.base.nvidia  # noqa: F401
import lightx2v_platform.ops.norm.ascend_npu.residual_add_triton as resadd_mod
from lightx2v_platform.base import global_var
from lightx2v_platform.ops.norm import get_residual_add_backend

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _eager_residual_add(x: torch.Tensor, update: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    out = x + gate * update
    return out.clamp(-65504, 65504) if out.dtype == torch.float16 else out


def test_platform_boundary_ast():
    """Lock the two-sided boundary: zero NPU checks in lightx2v/, zero lightx2v imports in platform ops."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]

    common_file = repo_root / "lightx2v" / "models" / "networks" / "qwen_image_21" / "infer" / "triton_ops.py"
    common_src = common_file.read_text(encoding="utf-8")
    tree = ast.parse(common_src)
    forbidden_re = re.compile(r"(?:^|[^a-z])(npu|ascend|torch_npu)(?:$|[^a-z])")

    def _has_forbidden(text: str) -> bool:
        norm = re.sub(r"([a-z])([A-Z])", r"\1_\2", text).lower()
        return forbidden_re.search(norm) is not None

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert not _has_forbidden(node.id), f"Unexpected NPU name {node.id} in {common_file}"
        elif isinstance(node, ast.Attribute):
            assert not _has_forbidden(node.attr), f"Unexpected NPU attr {node.attr} in {common_file}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not _has_forbidden(node.value), f"Unexpected NPU string {node.value!r} in {common_file}"

    for plat_file in (
        repo_root / "lightx2v_platform" / "ops" / "norm" / "__init__.py",
        repo_root / "lightx2v_platform" / "ops" / "norm" / "ascend_npu" / "residual_add_triton.py",
    ):
        ptree = ast.parse(plat_file.read_text(encoding="utf-8"))
        for node in ast.walk(ptree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "lightx2v" and not alias.name.startswith("lightx2v."), f"Forbidden lightx2v import {alias.name} in {plat_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "lightx2v" and not node.module.startswith("lightx2v."), f"Forbidden lightx2v import {node.module} in {plat_file}"


def test_backend_dispatch_non_npu_isolation():
    """Non-NPU platforms (including registered CudaDevice) resolve to None and CPU tensors are rejected."""
    with mock.patch.object(global_var, "PLATFORM", None):
        assert get_residual_add_backend() is None
    with mock.patch.object(global_var, "PLATFORM", "cuda"):
        assert get_residual_add_backend() is None

    x = torch.randn(16, 128, dtype=torch.bfloat16)
    u = torch.randn(16, 128, dtype=torch.bfloat16)
    g = torch.randn(1, 128, dtype=torch.bfloat16)
    assert not resadd_mod.can_use_fused_residual_add_npu(x, u, g)
    assert resadd_mod.fused_residual_add(x, u, g) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("gate_2d", [False, True])
@pytest.mark.parametrize(
    "L,D",
    [
        (1, 128),
        (17, 3072),
        (1025, 4096),
        (4096, 4096),
        (8192, 4096),
        (16384, 4096),
        (20000, 4096),
        (65, 6144),
    ],
)
def test_ascend_residual_add_bit_exact(dtype, gate_2d, L, D):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    x = torch.randn(L, D, device=dev, dtype=dtype)
    u = torch.randn(L, D, device=dev, dtype=dtype)
    g = torch.randn(1, D, device=dev, dtype=dtype) if gate_2d else torch.randn(D, device=dev, dtype=dtype)

    ref = _eager_residual_add(x, u, g)
    out = resadd_mod.fused_residual_add(x, u, g)
    assert out is not None
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_ascend_fp16_overflow_clamp_and_nan_preservation():
    dev = torch.device("npu:0")
    D = 128
    x = torch.zeros(6, D, device=dev, dtype=torch.float16)
    u = torch.zeros(6, D, device=dev, dtype=torch.float16)
    g = torch.ones(1, D, device=dev, dtype=torch.float16)

    # Row 0: positive add overflow -> +inf -> clamped to +65504.0
    x[0] = 60000.0
    u[0] = 60000.0
    # Row 1: negative add overflow -> -inf -> clamped to -65504.0
    x[1] = -60000.0
    u[1] = -60000.0
    # Row 2: NaN inputs preserved
    x[2, 0] = float("nan")
    u[2, 1] = float("nan")
    # Row 3: (+inf) + (-inf) -> NaN preserved
    x[3] = float("inf")
    u[3] = float("-inf")
    # Row 4: product overflow (300 * 300 -> +inf in FP16) -> clamped to +65504.0
    x[4] = 0.0
    u[4] = 300.0
    g[0, 0] = 300.0
    # Row 5: normal finite values
    x[5] = 1.5
    u[5] = -2.25

    ref = _eager_residual_add(x, u, g)
    out = resadd_mod.fused_residual_add(x, u, g)
    assert out is not None
    assert torch.equal(torch.isnan(out), torch.isnan(ref))
    valid = ~torch.isnan(ref)
    assert torch.equal(out[valid], ref[valid])
    assert (out[0] == 65504.0).all()
    assert (out[1] == -65504.0).all()
    assert torch.isnan(out[3]).all()
    assert out[4, 0] == 65504.0


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_ascend_zero_rows_and_wrapper_dispatch():
    import lightx2v_platform.base.ascend_npu  # noqa: F401
    from lightx2v.models.networks.qwen_image_21.infer import triton_ops

    dev = torch.device("npu:0")
    # Zero-row tensor returns cleanly both directly in backend and via triton_ops.
    x0 = torch.empty(0, 4096, device=dev, dtype=torch.bfloat16)
    u0 = torch.empty(0, 4096, device=dev, dtype=torch.bfloat16)
    g0 = torch.randn(1, 4096, device=dev, dtype=torch.bfloat16)
    direct0 = resadd_mod.fused_residual_add(x0, u0, g0)
    assert direct0 is not None
    assert direct0.shape == (0, 4096)
    assert direct0.dtype == torch.bfloat16

    with mock.patch.object(global_var, "PLATFORM", "ascend_npu"):
        out0 = triton_ops.fused_residual_add(x0, u0, g0)
        assert out0.shape == (0, 4096)
        assert out0.dtype == torch.bfloat16

        x = torch.randn(2048, 4096, device=dev, dtype=torch.bfloat16)
        u = torch.randn(2048, 4096, device=dev, dtype=torch.bfloat16)
        g = torch.randn(1, 4096, device=dev, dtype=torch.bfloat16)
        with mock.patch.object(resadd_mod, "fused_residual_add", wraps=resadd_mod.fused_residual_add) as spy:
            out = triton_ops.fused_residual_add(x, u, g)
            assert spy.call_count == 1
            assert torch.equal(out, _eager_residual_add(x, u, g))

        # Wrapper must bypass backend when compiling or under an active dispatch mode.
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert get_residual_add_backend() is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_ascend_guards_autograd_compile_format_env_and_shapes():
    dev = torch.device("npu:0")
    x = torch.randn(32, 128, device=dev, dtype=torch.bfloat16)
    u = torch.randn(32, 128, device=dev, dtype=torch.bfloat16)
    g = torch.randn(1, 128, device=dev, dtype=torch.bfloat16)

    # Inference tensors (requires_grad=False) still hit the fast path inside enable_grad().
    with torch.enable_grad():
        assert resadd_mod.can_use_fused_residual_add_npu(x, u, g)
        x_grad = x.clone().requires_grad_(True)
        assert not resadd_mod.can_use_fused_residual_add_npu(x_grad, u, g)

    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert not resadd_mod.can_use_fused_residual_add_npu(x, u, g)

    with mock.patch.object(resadd_mod, "_get_current_dispatch_mode", return_value=object()):
        assert not resadd_mod.can_use_fused_residual_add_npu(x, u, g)

    with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not resadd_mod.can_use_fused_residual_add_npu(x, u, g)

    with mock.patch.dict("os.environ", {"LIGHTX2V_NPU_RESIDUAL_ADD_TRITON": "0"}):
        assert not resadd_mod.can_use_fused_residual_add_npu(x, u, g)

    # Non-unit inner stride on gate rejected cleanly.
    g_strided = torch.randn(1, 256, device=dev, dtype=torch.bfloat16)[:, ::2]
    assert not resadd_mod.can_use_fused_residual_add_npu(x, u, g_strided)

    # Odd width (24 & -24 == 8 < 16) rejected cleanly.
    x_odd = torch.randn(16, 24, device=dev, dtype=torch.bfloat16)
    u_odd = torch.randn(16, 24, device=dev, dtype=torch.bfloat16)
    g_odd = torch.randn(1, 24, device=dev, dtype=torch.bfloat16)
    assert not resadd_mod.can_use_fused_residual_add_npu(x_odd, u_odd, g_odd)

    # Mismatched gate shapes rejected cleanly.
    assert not resadd_mod.can_use_fused_residual_add_npu(x, u, torch.randn(2, 128, device=dev, dtype=torch.bfloat16))
    assert not resadd_mod.can_use_fused_residual_add_npu(x, u, torch.randn(32, 1, device=dev, dtype=torch.bfloat16))
    # Non-contiguous input rejected cleanly.
    assert not resadd_mod.can_use_fused_residual_add_npu(x.t(), u.t(), g)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
