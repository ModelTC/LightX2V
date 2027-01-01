"""Tests for Ascend NPU persistent 2D row-tiled two-stream HY4 iHC backend."""

from __future__ import annotations

import ast
import pathlib
import re
import types
from unittest import mock

import pytest
import torch

from lightx2v_platform.base import global_var
from lightx2v_platform.ops.ihc import get_ihc_backend
from lightx2v_platform.ops.ihc.ascend_npu import ihc_triton as npu_mod
from lightx2v_platform.ops.ihc.ascend_npu.ihc_triton import (
    can_use_ihc_read_mix_npu,
    can_use_ihc_write_npu,
    ihc_read_mix_npu,
    ihc_write_npu,
    try_ihc_read_mix,
    try_ihc_write,
)

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _eager_read_mix(flat: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    n, two_d = flat.shape
    full = flat.view(n, 2, two_d // 2)
    return (pre.float().unsqueeze(-1) * full).sum(-2).to(out_dtype)


def _eager_write(states: torch.Tensor, update: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    return (states.float() + post.float().unsqueeze(-1) * update.float().unsqueeze(-2)).to(states.dtype)


def test_platform_dispatch_and_cpu_rejection():
    orig = global_var.PLATFORM
    try:
        global_var.PLATFORM = "ascend_npu"
        assert get_ihc_backend() is npu_mod

        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert get_ihc_backend() is None

        global_var.PLATFORM = "cuda"
        assert get_ihc_backend() is None

        global_var.PLATFORM = None
        assert get_ihc_backend() is None
    finally:
        global_var.PLATFORM = orig

    flat = torch.randn(4, 256, dtype=torch.float32)
    pre = torch.rand(4, 2, dtype=torch.float32)
    states = torch.randn(4, 2, 128, dtype=torch.bfloat16)
    update = torch.randn(4, 128, dtype=torch.bfloat16)
    assert not can_use_ihc_read_mix_npu(flat, pre, torch.bfloat16)
    assert try_ihc_read_mix(flat, pre, torch.bfloat16) is None
    assert not can_use_ihc_write_npu(states, update, pre)
    assert try_ihc_write(states, update, pre) is None
    with pytest.raises(ValueError):
        ihc_read_mix_npu(flat, pre, torch.bfloat16)
    with pytest.raises(ValueError):
        ihc_write_npu(states, update, pre)


def test_two_sided_platform_boundary_ast():
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    ihc_path = repo_root / "lightx2v/models/networks/neopp/infer/ihc_triton.py"
    tree = ast.parse(ihc_path.read_text(encoding="utf-8"))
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
            assert not word_pat.search(normalized), f"Forbidden platform token {tok!r} in {ihc_path}"

    for rel in (
        "lightx2v_platform/ops/ihc/__init__.py",
        "lightx2v_platform/ops/ihc/ascend_npu/__init__.py",
        "lightx2v_platform/ops/ihc/ascend_npu/ihc_triton.py",
    ):
        ptree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(ptree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("lightx2v.") and alias.name != "lightx2v"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("lightx2v.") and mod != "lightx2v"


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("strided_states", [False, True])
@pytest.mark.parametrize("n,d", [(0, 128), (1, 128), (17, 1536), (65, 3072), (129, 4096)])
def test_ihc_read_and_write_npu_bit_exact(n: int, d: int, strided_states: bool, dtype: torch.dtype):
    dev = torch.device("npu:0")
    torch.manual_seed(42)

    if strided_states and n > 0:
        backing = torch.randn(n, 3, d, device=dev, dtype=dtype)
        states = backing[:, ::2, :]
        assert not states.is_contiguous() and states.stride(-1) == 1
    else:
        states = torch.randn(n, 2, d, device=dev, dtype=dtype)
    update = torch.randn(n, d, device=dev, dtype=dtype)
    pre = torch.rand(n, 2, device=dev, dtype=torch.float32) + 1e-6
    post = 2.0 * torch.rand(n, 2, device=dev, dtype=torch.float32) + 1e-6

    flat = states.flatten(1).float().contiguous()
    ref_r = _eager_read_mix(flat, pre, dtype)
    got_r = ihc_read_mix_npu(flat, pre, dtype)
    assert torch.equal(got_r, ref_r)

    ref_w = _eager_write(states, update, post)
    got_w = ihc_write_npu(states, update, post)
    assert torch.equal(got_w, ref_w)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_neopp_ihc_triton_dispatch_and_guards():
    from lightx2v.models.networks.neopp.infer import ihc_triton as model_ihc

    dev = torch.device("npu:0")
    torch.manual_seed(42)
    n, d = 64, 3072
    states = torch.randn(n, 2, d, device=dev, dtype=torch.bfloat16)
    update = torch.randn(n, d, device=dev, dtype=torch.bfloat16)
    post = 2.0 * torch.rand(n, 2, device=dev, dtype=torch.float32) + 1e-6
    w = types.SimpleNamespace(
        proj_rw=types.SimpleNamespace(tensor=torch.randn(2 * d, 4, device=dev, dtype=torch.float32) * 0.05),
        bias_pre=types.SimpleNamespace(tensor=torch.zeros(2, device=dev, dtype=torch.float32)),
        alpha_pre=types.SimpleNamespace(tensor=torch.ones(2, device=dev, dtype=torch.float32)),
        bias_post=types.SimpleNamespace(tensor=torch.zeros(2, device=dev, dtype=torch.float32)),
        alpha_post=types.SimpleNamespace(tensor=torch.ones(2, device=dev, dtype=torch.float32)),
    )

    orig_plat = global_var.PLATFORM
    global_var.PLATFORM = "ascend_npu"
    try:
        with (
            mock.patch.object(npu_mod, "_launch_ihc_read_mix_npu", wraps=npu_mod._launch_ihc_read_mix_npu) as spy_r,
            mock.patch.object(npu_mod, "_launch_ihc_write_npu", wraps=npu_mod._launch_ihc_write_npu) as spy_w,
        ):
            vals, got_post = model_ihc.read(states, w)
            out_w = model_ihc.write(states, update, post)
            assert spy_r.call_count == 1
            assert spy_w.call_count == 1
            assert torch.equal(out_w, _eager_write(states, update, post))
            assert vals.shape == (n, d) and got_post.shape == (n, 2)

        # Guards: compile, autograd, dispatch mode, FRACTAL_NZ
        flat = states.flatten(1).float().contiguous()
        assert can_use_ihc_read_mix_npu(flat, post, torch.bfloat16)
        assert can_use_ihc_write_npu(states, update, post)

        with torch.enable_grad():
            assert can_use_ihc_write_npu(states, update, post)
            assert not can_use_ihc_write_npu(states.clone().requires_grad_(True), update, post)
            assert not can_use_ihc_read_mix_npu(flat.clone().requires_grad_(True), post, torch.bfloat16)

        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert not can_use_ihc_read_mix_npu(flat, post, torch.bfloat16)
            assert not can_use_ihc_write_npu(states, update, post)

        with mock.patch.object(npu_mod, "_get_current_dispatch_mode", return_value=object()):
            assert not can_use_ihc_read_mix_npu(flat, post, torch.bfloat16)
            assert not can_use_ihc_write_npu(states, update, post)

        with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
            assert not can_use_ihc_read_mix_npu(flat, post, torch.bfloat16)
            assert not can_use_ihc_write_npu(states, update, post)
    finally:
        global_var.PLATFORM = orig_plat
