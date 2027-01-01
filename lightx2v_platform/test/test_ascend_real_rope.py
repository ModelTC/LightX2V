import os
from unittest import mock

import pytest
import torch

from lightx2v.common.ops.rope import TorchRealRope
from lightx2v_platform.base import global_var
from lightx2v_platform.ops.rope import get_real_rope_backend
from lightx2v_platform.ops.rope.ascend_npu import (
    apply_real_rope_npu,
    can_use_real_rope_npu,
)

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _eager_torch_real_rope(rope: TorchRealRope, x: torch.Tensor, freqs, **kwargs) -> torch.Tensor:
    with mock.patch.dict(os.environ, {"LIGHTX2V_NPU_ROPE_TRITON": "0"}):
        return rope.apply_single(x, freqs, **kwargs)


def test_can_use_real_rope_npu_rejects_cpu():
    x = torch.randn(16, 4, 64, dtype=torch.bfloat16)
    cos = torch.randn(16, 32, dtype=torch.float32)
    sin = torch.randn(16, 32, dtype=torch.float32)
    assert not can_use_real_rope_npu(x, (cos, sin))
    assert apply_real_rope_npu(x, (cos, sin)) is None


def test_real_rope_triton_module_avoids_lightx2v_import():
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "ops/rope/ascend_npu/real_rope_triton.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("lightx2v."):
            raise AssertionError(f"Platform module must not import shared lightx2v package: {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "lightx2v" or alias.name.startswith("lightx2v."):
                    raise AssertionError(f"Platform module must not import shared lightx2v package: {alias.name}")


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_can_use_real_rope_npu_requires_ascend_triton(monkeypatch):
    import lightx2v_platform.ops.rope.ascend_npu.real_rope_triton as rt

    dev = torch.device("npu:0")
    x = torch.randn(32, 8, 128, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(32, 64, device=dev, dtype=torch.float32)
    sin = torch.randn(32, 64, device=dev, dtype=torch.float32)
    monkeypatch.setattr(rt, "_has_ascend_triton", lambda: False)
    assert not can_use_real_rope_npu(x, (cos, sin))
    assert apply_real_rope_npu(x, (cos, sin)) is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_platform_backend_resolves_ascend_real_rope(monkeypatch):
    import lightx2v_platform.base.ascend_npu  # noqa: F401

    monkeypatch.setattr(global_var, "PLATFORM", "ascend_npu")
    assert get_real_rope_backend() is apply_real_rope_npu
    with mock.patch("torch.compiler.is_compiling", return_value=True):
        assert get_real_rope_backend() is None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("layout", ["interleaved", "split_half"])
@pytest.mark.parametrize("pairwise", [True, False])
@pytest.mark.parametrize(
    ("shape", "rotary_dim"),
    [
        ((257, 24, 128), None),
        ((2, 131, 16, 128), None),
        ((128, 24, 128), 96),
        ((64, 7, 112), 64),
        ((64, 1, 64), 32),
        ((32, 8, 256), 256),
    ],
)
def test_torch_real_rope_npu_bitexact_shapes(
    monkeypatch,
    layout: str,
    pairwise: bool,
    shape: tuple[int, ...],
    rotary_dim: int | None,
):
    import lightx2v_platform.base.ascend_npu  # noqa: F401

    monkeypatch.setattr(global_var, "PLATFORM", "ascend_npu")
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    x = torch.randn(*shape, device=dev, dtype=torch.bfloat16)
    rot = shape[-1] if rotary_dim is None else rotary_dim
    width = rot // 2 if pairwise else rot
    freq_shape = (*shape[:-2], width)
    cos = torch.randn(*freq_shape, device=dev, dtype=torch.float32)
    sin = torch.randn(*freq_shape, device=dev, dtype=torch.float32)

    rope = TorchRealRope(layout=layout, compute_dtype=torch.float32)
    with torch.no_grad():
        assert can_use_real_rope_npu(x, (cos, sin), layout=layout, compute_dtype=torch.float32, rotary_dim=rotary_dim)
        ref = _eager_torch_real_rope(rope, x, (cos, sin), rotary_dim=rotary_dim)
        with mock.patch(
            "lightx2v.common.ops.rope.torch_rope.get_real_rope_backend",
            return_value=mock.Mock(wraps=apply_real_rope_npu),
        ) as mock_get:
            spy = mock_get.return_value
            out = rope.apply_single(x, (cos, sin), rotary_dim=rotary_dim)
            assert spy.call_count == 1
        assert torch.equal(out, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("layout", ["interleaved", "split_half"])
@pytest.mark.parametrize("pairwise", [True, False])
@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_torch_real_rope_npu_bitexact_dtypes(
    monkeypatch,
    layout: str,
    pairwise: bool,
    compute_dtype: torch.dtype,
    dtype: torch.dtype,
):
    import lightx2v_platform.base.ascend_npu  # noqa: F401

    monkeypatch.setattr(global_var, "PLATFORM", "ascend_npu")
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    x = torch.randn(128, 16, 128, device=dev, dtype=dtype)
    width = 64 if pairwise else 128
    cos = torch.randn(128, width, device=dev, dtype=compute_dtype)
    sin = torch.randn(128, width, device=dev, dtype=compute_dtype)

    rope = TorchRealRope(layout=layout, compute_dtype=compute_dtype)
    with torch.no_grad():
        assert can_use_real_rope_npu(x, (cos, sin), layout=layout, compute_dtype=compute_dtype)
        ref = _eager_torch_real_rope(rope, x, (cos, sin))
        out = rope.apply_single(x, (cos, sin))
        assert torch.equal(out, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("layout", ["interleaved", "split_half"])
def test_torch_real_rope_npu_mixed_dtypes_and_extremes(monkeypatch, layout: str):
    import lightx2v_platform.base.ascend_npu  # noqa: F401

    monkeypatch.setattr(global_var, "PLATFORM", "ascend_npu")
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    rope = TorchRealRope(layout=layout, compute_dtype=torch.float32)

    with torch.no_grad():
        # Mixed dtypes: BF16 x + BF16 cos/sin with FP32 compute_dtype (Cosmos3 / Qwen3VL pattern)
        x = torch.randn(128, 16, 128, device=dev, dtype=torch.bfloat16)
        cos = torch.randn(128, 64, device=dev, dtype=torch.bfloat16)
        sin = torch.randn(128, 64, device=dev, dtype=torch.bfloat16)
        assert can_use_real_rope_npu(x, (cos, sin), layout=layout, compute_dtype=torch.float32)
        assert torch.equal(rope.apply_single(x, (cos, sin)), _eager_torch_real_rope(rope, x, (cos, sin)))

        # Extreme finite values including signed zero
        vals = torch.tensor([0.0, -0.0, 1.0, -1.0, 1e-4, -1e-4, 123.5, -65000.0], device=dev, dtype=torch.bfloat16)
        xe = vals.repeat(16, 4, 16)[:, :4, :128].contiguous()
        ce = vals.repeat(16, 8)[:, :64].contiguous()
        se = vals.flip(0).repeat(16, 8)[:, :64].contiguous()
        assert torch.equal(rope.apply_single(xe, (ce, se)), _eager_torch_real_rope(rope, xe, (ce, se)))


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("layout", ["interleaved", "split_half"])
def test_torch_real_rope_npu_concat_and_batch_broadcast(monkeypatch, layout: str):
    import lightx2v_platform.base.ascend_npu  # noqa: F401

    monkeypatch.setattr(global_var, "PLATFORM", "ascend_npu")
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    rope = TorchRealRope(layout=layout, compute_dtype=torch.float32)

    with torch.no_grad():
        # Concatenated [S, D] real cos-sin cache (strided half slices)
        x3 = torch.randn(192, 16, 128, device=dev, dtype=torch.bfloat16)
        freqs_cat = torch.randn(192, 128, device=dev, dtype=torch.float32)
        assert can_use_real_rope_npu(x3, freqs_cat, layout=layout)
        ref3 = _eager_torch_real_rope(rope, x3, freqs_cat)
        out3 = rope.apply_single(x3, freqs_cat)
        assert torch.equal(out3, ref3)

        # 4D batch broadcast: x=[2, 128, 12, 128], cos/sin=[1, 128, 1, 64]
        x4 = torch.randn(2, 128, 12, 128, device=dev, dtype=torch.bfloat16)
        cos4 = torch.randn(1, 128, 1, 64, device=dev, dtype=torch.float32)
        sin4 = torch.randn(1, 128, 1, 64, device=dev, dtype=torch.float32)
        assert can_use_real_rope_npu(x4, (cos4, sin4), layout=layout)
        ref4 = _eager_torch_real_rope(rope, x4, (cos4, sin4))
        out4 = rope.apply_single(x4, (cos4, sin4))
        assert torch.equal(out4, ref4)

        # Raw complex tensor falls back cleanly (stride 2 on .real/.imag),
        # while prepare_freqs() converts to contiguous (cos, sin) and hits fast path.
        complex_freqs = torch.complex(
            torch.randn(192, 64, device=dev, dtype=torch.float32),
            torch.randn(192, 64, device=dev, dtype=torch.float32),
        )
        assert not can_use_real_rope_npu(x3, complex_freqs, layout=layout)
        assert torch.equal(rope.apply_single(x3, complex_freqs), _eager_torch_real_rope(rope, x3, complex_freqs))

        prepared = rope.prepare_freqs(complex_freqs)
        assert can_use_real_rope_npu(x3, prepared, layout=layout)
        q_out, k_out = rope.apply(x3, x3 * 0.5, prepared)
        q_ref = _eager_torch_real_rope(rope, x3, prepared)
        k_ref = _eager_torch_real_rope(rope, x3 * 0.5, prepared)
        assert torch.equal(q_out, q_ref)
        assert torch.equal(k_out, k_ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("layout", ["interleaved", "split_half"])
def test_torch_real_rope_npu_large_tokens_above_65535(monkeypatch, layout: str):
    import lightx2v_platform.base.ascend_npu  # noqa: F401

    monkeypatch.setattr(global_var, "PLATFORM", "ascend_npu")
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    x = torch.randn(70000, 4, 64, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(70000, 32, device=dev, dtype=torch.float32)
    sin = torch.randn(70000, 32, device=dev, dtype=torch.float32)
    rope = TorchRealRope(layout=layout, compute_dtype=torch.float32)
    with torch.no_grad():
        ref = _eager_torch_real_rope(rope, x, (cos, sin))
        out = rope.apply_single(x, (cos, sin))
        assert torch.equal(out, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_torch_real_rope_npu_guards(monkeypatch):
    import lightx2v_platform.base.ascend_npu  # noqa: F401

    monkeypatch.setattr(global_var, "PLATFORM", "ascend_npu")
    dev = torch.device("npu:0")
    x = torch.randn(32, 8, 128, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(32, 64, device=dev, dtype=torch.float32)
    sin = torch.randn(32, 64, device=dev, dtype=torch.float32)
    rope = TorchRealRope(layout="interleaved", compute_dtype=torch.float32)

    # Grad enabled -> rejected, eager fallback still works
    with torch.enable_grad():
        xg = x.clone().requires_grad_(True)
        assert not can_use_real_rope_npu(xg, (cos, sin))
        out_g = rope.apply_single(xg, (cos, sin))
        assert out_g.requires_grad

    with torch.no_grad():
        # Env kill-switch
        with mock.patch.dict(os.environ, {"LIGHTX2V_NPU_ROPE_TRITON": "0"}):
            assert not can_use_real_rope_npu(x, (cos, sin))

        # torch.compiler.is_compiling() guard
        with mock.patch("torch.compiler.is_compiling", return_value=True):
            assert not can_use_real_rope_npu(x, (cos, sin))

        # FRACTAL_NZ (29) guard
        with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
            assert not can_use_real_rope_npu(x, (cos, sin))
            assert apply_real_rope_npu(x, (cos, sin)) is None

        # Non-contiguous x
        assert not can_use_real_rope_npu(x.transpose(0, 1), (cos, sin))

        # unsqueeze_dim=-1 on 4D x + 2D cos/sin must NOT pass (prevents OOB read)
        x4_oob = torch.randn(1, 64, 16, 128, device=dev, dtype=torch.bfloat16)
        cos_2d = torch.randn(1, 64, device=dev, dtype=torch.float32)
        sin_2d = torch.randn(1, 64, device=dev, dtype=torch.float32)
        assert not can_use_real_rope_npu(x4_oob, (cos_2d, sin_2d), unsqueeze_dim=-1)
        assert apply_real_rope_npu(x4_oob, (cos_2d, sin_2d), unsqueeze_dim=-1) is None

        # Non-standard unsqueeze_dim=0 (SeedVR [H, S, D] layout) falls back safely
        x_hsd = torch.randn(8, 32, 128, device=dev, dtype=torch.bfloat16)
        assert not can_use_real_rope_npu(x_hsd, (cos, sin), unsqueeze_dim=0)
        ref_hsd = _eager_torch_real_rope(rope, x_hsd, (cos, sin), unsqueeze_dim=0)
        out_hsd = rope.apply_single(x_hsd, (cos, sin), unsqueeze_dim=0)
        assert torch.equal(out_hsd, ref_hsd)
