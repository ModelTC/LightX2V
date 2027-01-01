"""Unit tests for the Ascend NPU Triton Ulysses QKV pre/post layout backend."""

from __future__ import annotations

import ast
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

from lightx2v_platform.base import global_var
from lightx2v_platform.ops import a2a as platform_a2a
from lightx2v_platform.ops.a2a import ascend_npu as ascend_a2a
from lightx2v_platform.ops.a2a import get_ulysses_prepost_backend
from lightx2v_platform.ops.a2a.ascend_npu import ulysses_prepost_triton as npu_ulysses

_HAS_NPU = torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()
_requires_npu = pytest.mark.skipif(not _HAS_NPU, reason="Ascend NPU required")


def _eager_pack_qkv_fused(q, k, v, world_size, head_index=None):
    local_len, heads, hidden_dims = q.shape
    shard_heads = heads // world_size
    q4 = q.reshape(local_len, world_size, shard_heads, hidden_dims)
    k4 = k.reshape(local_len, world_size, shard_heads, hidden_dims)
    v4 = v.reshape(local_len, world_size, shard_heads, hidden_dims)
    if head_index is not None:
        hq = q4[:, :, head_index].transpose(0, 1)
        hk = k4[:, :, head_index].transpose(0, 1)
        hv = v4[:, :, head_index].transpose(0, 1)
        return torch.stack((hq, hk, hv), dim=2).unsqueeze(3).contiguous()
    return torch.stack((q4, k4, v4), dim=2).permute(1, 0, 2, 3, 4).contiguous()


def _eager_unpack_qkv_aux(qkv, aux_q, aux_k, aux_v, rank, world_size, aux_first, head_index=None):
    gq, gk, gv = qkv.flatten(0, 1).unbind(1)
    local_heads = aux_k.shape[1] // world_size
    start = rank * local_heads + (head_index or 0)
    count = 1 if head_index is not None else local_heads

    def _join(main, aux):
        if aux is None:
            return main.contiguous()
        a = aux[:, start : start + count, :]
        return torch.cat((a, main), dim=0) if aux_first else torch.cat((main, a), dim=0)

    return _join(gq, aux_q), _join(gk, aux_k), _join(gv, aux_v)


def test_platform_boundary_imports():
    """Lock down both sides of the lightx2v / lightx2v_platform boundary."""
    for mod in (platform_a2a, ascend_a2a, npu_ulysses):
        src = Path(inspect.getsourcefile(mod)).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("lightx2v.") and alias.name != "lightx2v", f"Forbidden import in {mod.__name__}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("lightx2v.") and node.module != "lightx2v", f"Forbidden import in {mod.__name__}: {node.module}"

    prepost_path = Path(inspect.getsourcefile(npu_ulysses)).parents[4] / "lightx2v" / "common" / "ops" / "attn" / "ulysses_prepost.py"
    prepost_src = prepost_path.read_text(encoding="utf-8")
    assert "torch_npu" not in prepost_src
    assert "ascend_npu" not in prepost_src


def test_get_ulysses_prepost_backend_respects_platform_and_compile():
    with mock.patch.object(global_var, "PLATFORM", None):
        assert get_ulysses_prepost_backend() is None
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert get_ulysses_prepost_backend() is None
    with mock.patch.object(global_var, "PLATFORM", "cuda"):
        assert get_ulysses_prepost_backend() is None


def test_has_ascend_triton_driver_and_find_spec_guards():
    with mock.patch.object(npu_ulysses, "_ASCEND_TRITON_AVAILABLE", None):
        with mock.patch.object(npu_ulysses, "triton", None):
            assert npu_ulysses._has_ascend_triton() is False

    # Active non-NPU driver must return False directly without consulting find_spec.
    fake_driver = SimpleNamespace(active=SimpleNamespace(get_current_target=lambda: SimpleNamespace(backend="cuda")))
    with mock.patch.object(npu_ulysses, "_ASCEND_TRITON_AVAILABLE", None):
        with mock.patch.object(npu_ulysses, "triton", object()):
            with mock.patch.dict("sys.modules", {"triton.runtime": SimpleNamespace(driver=fake_driver)}):
                with mock.patch.object(importlib.util, "find_spec", return_value=object()) as spy_spec:
                    assert npu_ulysses._has_ascend_triton() is False
                    assert spy_spec.call_count == 0

    # Broken/missing triton.backends parent package must not raise ModuleNotFoundError.
    failing_driver = SimpleNamespace(active=SimpleNamespace(get_current_target=mock.Mock(side_effect=RuntimeError("no driver"))))
    with mock.patch.object(npu_ulysses, "_ASCEND_TRITON_AVAILABLE", None):
        with mock.patch.object(npu_ulysses, "triton", object()):
            with mock.patch.dict("sys.modules", {"triton.runtime": SimpleNamespace(driver=failing_driver)}):
                with mock.patch.object(importlib.util, "find_spec", side_effect=ModuleNotFoundError("No module named 'triton.backends'")):
                    assert npu_ulysses._has_ascend_triton() is False


def test_can_use_ulysses_npu_requires_ascend_triton():
    q = torch.randn(4, 8, 64)
    with mock.patch.object(npu_ulysses, "_has_ascend_triton", return_value=False):
        assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q, q, q, world_size=2)
    with mock.patch.object(npu_ulysses, "_has_ascend_triton", return_value=True):
        assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q, q, q, world_size=2)


@_requires_npu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "local_len,heads,world_size,head_dim",
    [
        (1, 1, 1, 64),  # world_size=1, heads=1, local_len=1
        (1, 2, 2, 64),
        (17, 24, 2, 128),  # non-pow2 shard_heads=12
        (33, 40, 8, 128),  # non-pow2 shard_heads=5
        (64, 48, 4, 128),  # non-pow2 shard_heads=12
        (128, 32, 2, 128),  # pow2 shard_heads=16
        (19, 12, 3, 96),  # non-pow2 D=96 (block_c=32)
    ],
)
@pytest.mark.parametrize("head_index", [None, 0])
def test_pack_qkv_fused_bit_exact(dtype, local_len, heads, world_size, head_dim, head_index):
    torch.manual_seed(42)
    dev = torch.device("npu:0")
    q = torch.randn(local_len, heads, head_dim, device=dev, dtype=dtype)
    k = torch.randn(local_len, heads, head_dim, device=dev, dtype=dtype)
    v = torch.randn(local_len, heads, head_dim, device=dev, dtype=dtype)

    with torch.no_grad():
        assert npu_ulysses.can_use_ulysses_pack_qkv_npu(q, k, v, world_size, head_index=head_index)
        out = npu_ulysses.pack_qkv_fused(q, k, v, world_size, head_index=head_index)
        ref = _eager_pack_qkv_fused(q, k, v, world_size, head_index=head_index)
        assert out is not None
        assert out.shape == ref.shape and out.dtype == ref.dtype and out.is_contiguous()
        assert torch.equal(out, ref)


@_requires_npu
@pytest.mark.parametrize("head_index", [None, 2])
def test_pack_qkv_fused_strided_asymmetric_and_broadcast_views(head_index):
    """Verify packed-QKV, non-contiguous dim-1, asymmetric strides, and zero-stride expand views."""
    torch.manual_seed(7)
    dev = torch.device("npu:0")
    packed = torch.randn(37, 3, 24, 128, device=dev, dtype=torch.bfloat16)
    q1, k1, v1 = packed.unbind(dim=1)

    packed2 = torch.randn(37, 24, 3, 128, device=dev, dtype=torch.bfloat16)
    q2, k2, v2 = packed2.unbind(dim=2)

    # Asymmetric strides: q/k contiguous, v non-contiguous dim-1.
    q3 = q1.contiguous()
    k3 = k1.contiguous()
    v3 = v2

    # Broadcast / zero-stride views along dim-0 and dim-1.
    q4 = torch.randn(1, 24, 128, device=dev, dtype=torch.bfloat16).expand(37, 24, 128)
    k4 = torch.randn(37, 1, 128, device=dev, dtype=torch.bfloat16).expand(37, 24, 128)
    v4 = torch.randn(1, 1, 128, device=dev, dtype=torch.bfloat16).expand(37, 24, 128)

    with torch.no_grad():
        for q, k, v in ((q1, k1, v1), (q2, k2, v2), (q3, k3, v3), (q4, k4, v4)):
            assert npu_ulysses.can_use_ulysses_pack_qkv_npu(q, k, v, world_size=4, head_index=head_index)
            out = npu_ulysses.pack_qkv_fused(q, k, v, world_size=4, head_index=head_index)
            ref = _eager_pack_qkv_fused(q, k, v, world_size=4, head_index=head_index)
            assert out is not None
            assert torch.equal(out, ref)


@_requires_npu
def test_pack_and_unpack_large_seq_gt_65535():
    """Verify persistent grids stay <= 65535 and match eager for S > 65535 on both pack and unpack."""
    torch.manual_seed(11)
    dev = torch.device("npu:0")
    q = torch.randn(66000, 4, 64, device=dev, dtype=torch.bfloat16)
    k = torch.randn(66000, 4, 64, device=dev, dtype=torch.bfloat16)
    v = torch.randn(66000, 4, 64, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        packed = npu_ulysses.pack_qkv_fused(q, k, v, world_size=2)
        ref_packed = _eager_pack_qkv_fused(q, k, v, world_size=2)
        assert packed is not None and torch.equal(packed, ref_packed)

        # Unpack over main_global_len = 2 * 34000 = 68000 > 65535.
        qkv = packed[:, :34000].contiguous()
        aq = torch.randn(16, 4, 64, device=dev, dtype=torch.bfloat16)
        ak = torch.randn(16, 4, 64, device=dev, dtype=torch.bfloat16)
        av = torch.randn(16, 4, 64, device=dev, dtype=torch.bfloat16)
        oq, ok, ov = npu_ulysses.unpack_qkv_aux(qkv, aq, ak, av, rank=1, world_size=2, aux_first=True)
        rq, rk, rv = _eager_unpack_qkv_aux(qkv, aq, ak, av, rank=1, world_size=2, aux_first=True)
        assert torch.equal(oq, rq) and torch.equal(ok, rk) and torch.equal(ov, rv)


@_requires_npu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("aux_first", [True, False])
@pytest.mark.parametrize("q_only", [False, True])
@pytest.mark.parametrize("rank,head_index", [(0, None), (3, None), (2, 1)])
def test_unpack_qkv_aux_bit_exact(dtype, aux_first, q_only, rank, head_index):
    torch.manual_seed(19)
    dev = torch.device("npu:0")
    world_size, local_len, full_heads, head_dim = 4, 29, 24, 128
    shard_heads = 1 if head_index is not None else full_heads // world_size
    aux_len = 37

    qkv = torch.randn(world_size, local_len, 3, shard_heads, head_dim, device=dev, dtype=dtype)
    aux_q = None if q_only else torch.randn(aux_len, full_heads, head_dim, device=dev, dtype=dtype)
    aux_k = torch.randn(aux_len, full_heads, head_dim, device=dev, dtype=dtype)
    aux_v = torch.randn(aux_len, full_heads, head_dim, device=dev, dtype=dtype)

    with torch.no_grad():
        assert npu_ulysses.can_use_ulysses_unpack_qkv_aux_npu(qkv, aux_q, aux_k, aux_v, rank, world_size, aux_first, head_index=head_index)
        oq, ok, ov = npu_ulysses.unpack_qkv_aux(qkv, aux_q, aux_k, aux_v, rank, world_size, aux_first, head_index=head_index)
        rq, rk, rv = _eager_unpack_qkv_aux(qkv, aux_q, aux_k, aux_v, rank, world_size, aux_first, head_index=head_index)
        assert oq.is_contiguous() and ok.is_contiguous() and ov.is_contiguous()
        assert torch.equal(oq, rq) and torch.equal(ok, rk) and torch.equal(ov, rv)


@_requires_npu
def test_unpack_qkv_aux_size1_and_world1():
    torch.manual_seed(29)
    dev = torch.device("npu:0")
    qkv = torch.randn(1, 1, 3, 1, 64, device=dev, dtype=torch.bfloat16)
    aq = torch.randn(1, 1, 64, device=dev, dtype=torch.bfloat16)
    ak = torch.randn(1, 1, 64, device=dev, dtype=torch.bfloat16)
    av = torch.randn(1, 1, 64, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        for aux_first in (True, False):
            oq, ok, ov = npu_ulysses.unpack_qkv_aux(qkv, aq, ak, av, rank=0, world_size=1, aux_first=aux_first)
            rq, rk, rv = _eager_unpack_qkv_aux(qkv, aq, ak, av, rank=0, world_size=1, aux_first=aux_first)
            assert torch.equal(oq, rq) and torch.equal(ok, rk) and torch.equal(ov, rv)


@_requires_npu
@pytest.mark.parametrize("q_only", [False, True])
def test_unpack_qkv_aux_strided_aux_bit_exact(q_only):
    """Verify non-contiguous dim-1 aux tensors (CONTIG_AUX_SHARD=False)."""
    torch.manual_seed(23)
    dev = torch.device("npu:0")
    world_size, local_len, full_heads, head_dim = 4, 21, 20, 128
    shard_heads = full_heads // world_size
    rank = 3
    aux_len = 19

    qkv = torch.randn(world_size, local_len, 3, shard_heads, head_dim, device=dev, dtype=torch.bfloat16)
    aux_packed = torch.randn(aux_len, full_heads, 3, head_dim, device=dev, dtype=torch.bfloat16)
    aq, ak, av = aux_packed.unbind(dim=2)
    if q_only:
        aq = None

    with torch.no_grad():
        assert npu_ulysses.can_use_ulysses_unpack_qkv_aux_npu(qkv, aq, ak, av, rank, world_size, aux_first=True)
        oq, ok, ov = npu_ulysses.unpack_qkv_aux(qkv, aq, ak, av, rank, world_size, aux_first=True)
        rq, rk, rv = _eager_unpack_qkv_aux(qkv, aq, ak, av, rank, world_size, aux_first=True)
        assert torch.equal(oq, rq) and torch.equal(ok, rk) and torch.equal(ov, rv)


@_requires_npu
@pytest.mark.parametrize("head_index", [None, 2])
@pytest.mark.parametrize("aux_first", [True, False])
@pytest.mark.parametrize("q_only", [False, True])
def test_torch_ulysses_prepost_dispatches_to_ascend_backend(head_index, aux_first, q_only):
    from lightx2v.common.ops.attn.ulysses_prepost import TorchUlyssesPrePost

    torch.manual_seed(31)
    dev = torch.device("npu:0")
    q = torch.randn(23, 24, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(23, 24, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(23, 24, 128, device=dev, dtype=torch.bfloat16)
    aq = None if q_only else torch.randn(11, 24, 128, device=dev, dtype=torch.bfloat16)
    ak = torch.randn(11, 24, 128, device=dev, dtype=torch.bfloat16)
    av = torch.randn(11, 24, 128, device=dev, dtype=torch.bfloat16)

    with mock.patch.object(global_var, "PLATFORM", "ascend_npu"):
        with mock.patch.object(npu_ulysses, "pack_qkv_fused", wraps=npu_ulysses.pack_qkv_fused) as spy_pack:
            packed_npu = TorchUlyssesPrePost.pack_qkv(q, k, v, world_size=2, qkv_fusion=True, head_index=head_index)
            assert spy_pack.call_count == 1
        with mock.patch.object(npu_ulysses, "unpack_qkv_aux", wraps=npu_ulysses.unpack_qkv_aux) as spy_unpack:
            unpacked_npu = TorchUlyssesPrePost.unpack_qkv(packed_npu, q, k, v, aq, ak, av, rank=1, world_size=2, aux_first=aux_first, head_index=head_index)
            assert spy_unpack.call_count == 1

    with mock.patch.object(global_var, "PLATFORM", None):
        packed_ref = TorchUlyssesPrePost.pack_qkv(q, k, v, world_size=2, qkv_fusion=True, head_index=head_index)
        unpacked_ref = TorchUlyssesPrePost.unpack_qkv(packed_ref, q, k, v, aq, ak, av, rank=1, world_size=2, aux_first=aux_first, head_index=head_index)

    assert torch.equal(packed_npu[0][0], packed_ref[0][0])
    for a, b in zip(unpacked_npu, unpacked_ref):
        assert torch.equal(a, b)


@_requires_npu
def test_torch_ulysses_prepost_fallbacks():
    """Verify GQA, empty/None aux, and mismatched aux head counts stay on eager fallback."""
    from lightx2v.common.ops.attn.ulysses_prepost import TorchUlyssesPrePost

    dev = torch.device("npu:0")
    q = torch.randn(16, 16, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(16, 16, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(16, 16, 128, device=dev, dtype=torch.bfloat16)
    k_gqa = torch.randn(16, 8, 128, device=dev, dtype=torch.bfloat16)
    v_gqa = torch.randn(16, 8, 128, device=dev, dtype=torch.bfloat16)

    with mock.patch.object(global_var, "PLATFORM", "ascend_npu"):
        with mock.patch.object(npu_ulysses, "pack_qkv_fused", wraps=npu_ulysses.pack_qkv_fused) as spy_pack:
            # GQA falls back without calling fused pack.
            gqa_packed = TorchUlyssesPrePost.pack_qkv(q, k_gqa, v_gqa, world_size=2, qkv_fusion=True)
            assert len(gqa_packed) == 3 and spy_pack.call_count == 0
            # qkv_fusion=False falls back.
            unfused = TorchUlyssesPrePost.pack_qkv(q, k, v, world_size=2, qkv_fusion=False)
            assert len(unfused) == 3 and spy_pack.call_count == 0

        packed = TorchUlyssesPrePost.pack_qkv(q, k, v, world_size=2, qkv_fusion=True)
        with mock.patch.object(npu_ulysses, "unpack_qkv_aux", wraps=npu_ulysses.unpack_qkv_aux) as spy_unpack:
            # aux_k=None and empty aux_k do not enter unpack_qkv_aux.
            TorchUlyssesPrePost.unpack_qkv(packed, q, k, v, None, None, None, rank=0, world_size=2, aux_first=True)
            empty_aux = torch.empty(0, 16, 128, device=dev, dtype=torch.bfloat16)
            TorchUlyssesPrePost.unpack_qkv(packed, q, k, v, empty_aux, empty_aux, empty_aux, rank=0, world_size=2, aux_first=True)
            assert spy_unpack.call_count == 0

        # Mismatched aux_k.shape[1] != q.shape[1] must not silently divert from eager.
        qkv_1h = TorchUlyssesPrePost.pack_qkv(q, k, v, world_size=2, qkv_fusion=True, head_index=0)
        bad_aux = torch.randn(4, 8, 128, device=dev, dtype=torch.bfloat16)
        with mock.patch.object(npu_ulysses, "unpack_qkv_aux", wraps=npu_ulysses.unpack_qkv_aux) as spy_unpack:
            with pytest.raises(RuntimeError):
                TorchUlyssesPrePost.unpack_qkv(qkv_1h, q, k, v, bad_aux, bad_aux, bad_aux, rank=1, world_size=2, aux_first=True, head_index=0)
            assert spy_unpack.call_count == 0


@_requires_npu
def test_guards_grad_fractal_nz_env_and_invalid_inputs():
    dev = torch.device("npu:0")
    q = torch.randn(16, 16, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(16, 16, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(16, 16, 128, device=dev, dtype=torch.bfloat16)
    qkv = torch.randn(2, 16, 3, 8, 128, device=dev, dtype=torch.bfloat16)
    ak = torch.randn(8, 16, 128, device=dev, dtype=torch.bfloat16)
    av = torch.randn(8, 16, 128, device=dev, dtype=torch.bfloat16)

    # requires_grad=False tensors work even outside torch.no_grad(); requires_grad=True falls back.
    with torch.enable_grad():
        assert npu_ulysses.can_use_ulysses_pack_qkv_npu(q, k, v, world_size=2)
        assert npu_ulysses.can_use_ulysses_unpack_qkv_aux_npu(qkv, ak, ak, av, 0, 2, True)
        q_grad = q.detach().requires_grad_(True)
        qkv_grad = qkv.detach().requires_grad_(True)
        assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q_grad, k, v, world_size=2)
        assert not npu_ulysses.can_use_ulysses_unpack_qkv_aux_npu(qkv_grad, ak, ak, av, 0, 2, True)

    with torch.no_grad():
        with mock.patch.dict("os.environ", {"LIGHTX2V_NPU_ULYSSES_TRITON": "0"}):
            assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q, k, v, world_size=2)
            assert not npu_ulysses.can_use_ulysses_unpack_qkv_aux_npu(qkv, ak, ak, av, 0, 2, True)

        # FRACTAL_NZ (format=29) must be rejected.
        with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
            assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q, k, v, world_size=2)
            assert not npu_ulysses.can_use_ulysses_unpack_qkv_aux_npu(qkv, ak, ak, av, 0, 2, True)

        # Non-unit inner stride, non-contiguous qkv, unsupported dtype, mismatched dtype, bad rank/bool.
        q_bad = q.transpose(1, 2)
        assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q_bad, q_bad, q_bad, world_size=2)
        assert not npu_ulysses.can_use_ulysses_unpack_qkv_aux_npu(qkv.transpose(0, 1), ak, ak, av, 0, 2, True)
        assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q, k.float(), v, world_size=2)
        q_f64 = torch.randn(4, 4, 32, device=dev, dtype=torch.float64)
        assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q_f64, q_f64, q_f64, world_size=2)
        assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q, k, v, world_size=True)
        assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q, k, v, world_size=2, head_index=-1)
        assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q, k, v, world_size=2, head_index=True)
        assert not npu_ulysses.can_use_ulysses_unpack_qkv_aux_npu(qkv, ak, ak, av, -1, 2, True)
        assert not npu_ulysses.can_use_ulysses_unpack_qkv_aux_npu(qkv, ak, ak, av, True, 2, True)

        # tile_axis = shard_heads * D = 1 * 12 = 12 (not divisible by 16) falls back cleanly.
        q_odd = torch.randn(8, 2, 12, device=dev, dtype=torch.bfloat16)
        assert not npu_ulysses.can_use_ulysses_pack_qkv_npu(q_odd, q_odd, q_odd, world_size=2)
