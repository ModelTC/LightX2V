"""Ascend NPU parity, >65535 grid, cache, and guard tests for MAGI-2 v1 & v2 mHC Triton ops."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:
    torch_npu = None

from lightx2v.models.networks.magi2 import kernels as magi2_kernels
from lightx2v_platform.ops.magi2.ascend_npu import kernels as ascend_kernels
from lightx2v_platform.ops.magi2.ascend_npu import mhc_triton as npu_mhc

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
_NPU_TRITON_ONLY = pytest.mark.skipif(not (_HAS_NPU and npu_mhc.triton is not None), reason="Requires Ascend NPU with Triton")


def test_can_use_npu_mhc_rejects_cpu():
    x = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    assert not npu_mhc.can_use_npu_mhc(x)


def _eager_v1_pre(streams, mhc_nw, phi_fused, alpha_pre, bias_pre, matmul_scale, mhc_eps, out_nw, out_eps, mod_ids, mhc_mod, out_mod):
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    flat = streams.reshape(tokens, k_dim).float()
    rms = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + mhc_eps)
    n_cols = phi_fused.shape[1]
    nw = mhc_nw.float().reshape(mhc_mod, k_dim)
    w_f = nw.unsqueeze(-1) * phi_fused.float().unsqueeze(0)
    if mhc_mod == 1:
        fused = torch.matmul(rms, w_f[0])
    else:
        fused = torch.empty((tokens, n_cols), dtype=torch.float32, device=streams.device)
        for mod in range(mhc_mod):
            mask = mod_ids == mod
            if mask.any():
                fused[mask] = torch.matmul(rms[mask], w_f[mod])
    h_pre, h_post, h_res = torch.split(fused, [num_stream, num_stream, num_stream * num_stream], dim=-1)
    gate = torch.sigmoid(alpha_pre.float() * matmul_scale * h_pre + bias_pre.float())
    x_in = torch.einsum("tn,tnc->tc", gate.to(streams.dtype), streams)
    xf = x_in.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + out_eps)
    if out_mod == 1:
        x_norm = (xf * out_nw.float()).to(streams.dtype)
    else:
        w2 = out_nw.float().reshape(out_mod, hidden).index_select(0, mod_ids)
        x_norm = (xf * w2).to(streams.dtype)
    return x_norm, h_post, h_res.view(tokens, num_stream, num_stream)


def _eager_v2_pre(streams, proj_w, bias, mhc_eps, out_nw, out_eps, mod_ids, mhc_mod, out_mod):
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    flat = streams.reshape(tokens, k_dim).float()
    rms = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + mhc_eps)
    n_cols = proj_w.shape[0] // mhc_mod
    w_f = proj_w.float().reshape(mhc_mod, n_cols, k_dim)
    if mhc_mod == 1:
        fused = F.linear(rms, w_f[0]) + bias.float()
    else:
        fused = torch.empty((tokens, n_cols), dtype=torch.float32, device=streams.device)
        for mod in range(mhc_mod):
            mask = mod_ids == mod
            if mask.any():
                fused[mask] = F.linear(rms[mask], w_f[mod]) + bias.float()
    h_pre, h_post, h_res = torch.split(fused, [num_stream, num_stream, num_stream * num_stream], dim=-1)
    gate = torch.sigmoid(h_pre).to(streams.dtype).float()
    x_in = torch.einsum("tn,tnc->tc", gate, streams.float()).to(streams.dtype)
    xf = x_in.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + out_eps)
    if out_mod == 1:
        x_norm = (xf * out_nw.float()).to(streams.dtype)
    else:
        w2 = out_nw.float().reshape(out_mod, hidden).index_select(0, mod_ids)
        x_norm = (xf * w2).to(streams.dtype)
    return x_norm, h_post, h_res.view(tokens, num_stream, num_stream)


def _make_mod_ids(tokens: int, num_mod: int) -> torch.Tensor:
    if num_mod == 1:
        return torch.zeros(tokens, device="npu", dtype=torch.int64)
    c0 = tokens // 3
    c1 = tokens // 3
    return torch.cat(
        [
            torch.zeros(c0, device="npu", dtype=torch.int64),
            torch.ones(c1, device="npu", dtype=torch.int64),
            torch.full((tokens - c0 - c1,), 2, device="npu", dtype=torch.int64),
        ]
    )


@_NPU_TRITON_ONLY
@pytest.mark.parametrize(
    "tokens,hidden,mhc_mod,out_mod",
    [
        (64, 256, 1, 1),
        (128, 6144, 1, 1),
        (96, 6144, 3, 3),
        (70000, 64, 1, 1),
    ],
)
def test_magi2_v1_mhc_pre_norm_fused_npu_parity(tokens, hidden, mhc_mod, out_mod):
    torch.manual_seed(42)
    k_dim = 4 * hidden
    streams = torch.randn(tokens, 4, hidden, device="npu", dtype=torch.bfloat16)
    mhc_nw = torch.randn(mhc_mod * k_dim, device="npu", dtype=torch.float32) * 0.5 + 1.0
    phi_fused = torch.randn(k_dim, 24, device="npu", dtype=torch.float32) * 0.01
    alpha_pre = torch.tensor([0.1], device="npu", dtype=torch.float32)
    bias_pre = torch.randn(4, device="npu", dtype=torch.float32) * 0.1
    out_nw = torch.randn(out_mod * hidden, device="npu", dtype=torch.bfloat16)
    mod_ids = _make_mod_ids(tokens, mhc_mod)

    with (
        torch.no_grad(),
        patch.object(npu_mhc, "_launch_pre_mix_rmsnorm_npu", wraps=npu_mhc._launch_pre_mix_rmsnorm_npu) as spy,
    ):
        xn, hp, hr = magi2_kernels.magi2_mhc_pre_norm_fused_op(streams, mhc_nw, phi_fused, alpha_pre, bias_pre, 0.5, 1e-6, out_nw, 1e-6, mod_ids, mhc_mod, out_mod)
        assert spy.call_count == 1
        rxn, rhp, rhr = _eager_v1_pre(streams, mhc_nw, phi_fused, alpha_pre, bias_pre, 0.5, 1e-6, out_nw, 1e-6, mod_ids, mhc_mod, out_mod)
    torch.testing.assert_close(xn.float(), rxn.float(), atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(hp, rhp, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(hr, rhr, atol=3e-2, rtol=2e-2)


@_NPU_TRITON_ONLY
@pytest.mark.parametrize(
    "tokens,hidden,mhc_mod,out_mod",
    [
        (64, 256, 1, 1),
        (128, 6144, 1, 1),
        (96, 6144, 3, 3),
        (70000, 64, 1, 1),
    ],
)
def test_magi2_v2_mhc_pre_norm_fused_npu_parity(tokens, hidden, mhc_mod, out_mod):
    torch.manual_seed(42)
    k_dim = 4 * hidden
    streams = torch.randn(tokens, 4, hidden, device="npu", dtype=torch.bfloat16)
    proj_w = torch.randn(mhc_mod * 24, k_dim, device="npu", dtype=torch.float32) * 0.01
    bias = torch.randn(24, device="npu", dtype=torch.float32) * 0.1
    out_nw = torch.randn(out_mod * hidden, device="npu", dtype=torch.float32)
    mod_ids = _make_mod_ids(tokens, mhc_mod)

    with (
        torch.no_grad(),
        patch.object(npu_mhc, "_launch_pre_mix_rmsnorm_npu", wraps=npu_mhc._launch_pre_mix_rmsnorm_npu) as spy,
    ):
        xn, hp, hr = magi2_kernels.magi2_v2_mhc_pre_norm_fused_op(streams, proj_w, bias, 1e-6, out_nw, 1e-6, mod_ids, mhc_mod, out_mod)
        assert spy.call_count == 1
        rxn, rhp, rhr = _eager_v2_pre(streams, proj_w, bias, 1e-6, out_nw, 1e-6, mod_ids, mhc_mod, out_mod)
    torch.testing.assert_close(xn.float(), rxn.float(), atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(hp, rhp, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(hr, rhr, atol=3e-2, rtol=2e-2)


@_NPU_TRITON_ONLY
@pytest.mark.parametrize("tokens,hidden,dtype", [(64, 6144, torch.bfloat16), (64, 256, torch.float16), (70000, 64, torch.bfloat16)])
def test_magi2_v1_and_v2_sinkhorn_post_mix_npu_parity(tokens, hidden, dtype):
    torch.manual_seed(42)
    streams = torch.randn(tokens, 4, hidden, device="npu", dtype=dtype)
    block_out = torch.randn(tokens, hidden, device="npu", dtype=dtype)
    h_post = torch.randn(tokens, 4, device="npu", dtype=torch.float32) * 0.2
    h_res = torch.randn(tokens, 4, 4, device="npu", dtype=torch.float32) * 0.2
    alpha_post = torch.tensor([0.1], device="npu", dtype=torch.float32)
    bias_post = torch.randn(4, device="npu", dtype=torch.float32) * 0.1
    alpha_res = torch.tensor([0.1], device="npu", dtype=torch.float32)
    bias_res = torch.randn(4, 4, device="npu", dtype=torch.float32) * 0.1

    with (
        torch.no_grad(),
        patch.object(npu_mhc, "_launch_post_mix_npu", wraps=npu_mhc._launch_post_mix_npu) as spy,
    ):
        # v1
        out_v1 = magi2_kernels.magi2_mhc_sinkhorn_mix_output_op(streams, block_out, h_post, h_res, alpha_post, bias_post, alpha_res, bias_res, 0.5, 20, 1e-6)
        assert spy.call_count == 1
        post1 = 2.0 * torch.sigmoid(alpha_post * 0.5 * h_post + bias_post)
        h1 = alpha_res * 0.5 * h_res + bias_res
        m1 = torch.exp(h1 - h1.amax(dim=(-2, -1), keepdim=True))
        for _ in range(20):
            m1 = m1 / (m1.sum(dim=-2, keepdim=True) + 1e-6)
            m1 = m1 / (m1.sum(dim=-1, keepdim=True) + 1e-6)
        ref_v1 = torch.einsum("tij,tjc->tic", m1.to(dtype), streams) + torch.einsum("tn,tc->tnc", post1.to(dtype), block_out)
        torch.testing.assert_close(out_v1.float(), ref_v1.float(), atol=5e-2, rtol=2e-2)

        # v2 out-of-place & in-place (including aliased block_out storage safety)
        out_v2 = magi2_kernels.mix_residual_streams(streams, block_out, h_post, h_res, 20, 1e-6, inplace=False)
        streams_ip = streams.clone()
        out_v2_ip = magi2_kernels.mix_residual_streams(streams_ip, block_out, h_post, h_res, 20, 1e-6, inplace=True)
        assert spy.call_count == 3
        assert out_v2_ip.data_ptr() == streams_ip.data_ptr()
        assert torch.equal(out_v2_ip, out_v2)

        # Aliased block_out view into streams with inplace=True must avoid data race.
        streams_alias = streams.clone()
        alias_block = streams_alias[:, 0, :]
        ref_alias = magi2_kernels.mix_residual_streams(streams_alias.clone(), alias_block.clone(), h_post, h_res, 20, 1e-6, inplace=False)
        out_alias = magi2_kernels.mix_residual_streams(streams_alias, alias_block, h_post, h_res, 20, 1e-6, inplace=True)
        assert out_alias.data_ptr() == streams_alias.data_ptr()
        assert torch.equal(out_alias, ref_alias)

        post2 = (2.0 * torch.sigmoid(h_post)).to(dtype).float()
        m2 = torch.softmax(h_res, dim=-1) + 1e-6
        for _ in range(20):
            m2 = m2 / (m2.sum(dim=-2, keepdim=True) + 1e-6)
            m2 = m2 / (m2.sum(dim=-1, keepdim=True) + 1e-6)
        m2 = m2.to(dtype).float()
        ref_v2 = (torch.einsum("tij,tjc->tic", m2, streams.float()) + torch.einsum("tn,tc->tnc", post2, block_out.float())).to(dtype)
        torch.testing.assert_close(out_v2.float(), ref_v2.float(), atol=5e-2, rtol=2e-2)


@_NPU_TRITON_ONLY
def test_magi2_mhc_npu_cache_invalidation_and_inference_mode():
    torch.manual_seed(42)
    t, c = 16, 64
    streams = torch.randn(t, 4, c, device="npu", dtype=torch.bfloat16)
    proj_w = torch.randn(24, 4 * c, device="npu", dtype=torch.float32) * 0.01
    bias = torch.randn(24, device="npu", dtype=torch.float32) * 0.1
    out_nw = torch.randn(c, device="npu", dtype=torch.float32)
    mod_ids = torch.zeros(t, device="npu", dtype=torch.int64)

    magi2_kernels.clear_magi2_runtime_caches()
    with torch.no_grad():
        _, hp1, _ = magi2_kernels.magi2_v2_mhc_pre_norm_fused_op(streams, proj_w, bias, 1e-6, out_nw, 1e-6, mod_ids, 1, 1)
        assert len(npu_mhc._NPU_V2_W_HILO_CACHE) == 1
        # In-place weight mutation must invalidate cache via _version.
        proj_w.mul_(-1.0)
        _, hp2, _ = magi2_kernels.magi2_v2_mhc_pre_norm_fused_op(streams, proj_w, bias, 1e-6, out_nw, 1e-6, mod_ids, 1, 1)
        assert not torch.allclose(hp1, hp2)
        magi2_kernels.clear_magi2_runtime_caches()
        assert len(npu_mhc._NPU_V2_W_HILO_CACHE) == 0

    # inference_mode tensors must bypass caching cleanly so in-place reuse never serves stale weights.
    with torch.inference_mode():
        inf_streams = torch.randn(t, 4, c, device="npu", dtype=torch.bfloat16)
        inf_w = torch.randn(24, 4 * c, device="npu", dtype=torch.float32) * 0.01
        inf_b = torch.zeros(24, device="npu", dtype=torch.float32)
        inf_nw = torch.ones(c, device="npu", dtype=torch.float32)
        inf_ids = torch.zeros(t, device="npu", dtype=torch.int64)
        _, hp_a, _ = magi2_kernels.magi2_v2_mhc_pre_norm_fused_op(inf_streams, inf_w, inf_b, 1e-6, inf_nw, 1e-6, inf_ids, 1, 1)
        assert len(npu_mhc._NPU_V2_W_HILO_CACHE) == 0
        inf_w.mul_(-1.0)
        _, hp_b, _ = magi2_kernels.magi2_v2_mhc_pre_norm_fused_op(inf_streams, inf_w, inf_b, 1e-6, inf_nw, 1e-6, inf_ids, 1, 1)
        torch.testing.assert_close(hp_b, -hp_a, atol=2e-2, rtol=2e-2)


@_NPU_TRITON_ONLY
def test_magi2_mhc_npu_guards_fractal_nz_autograd_compile_and_env(monkeypatch):
    torch.manual_seed(42)
    t, c = 16, 64
    streams = torch.randn(t, 4, c, device="npu", dtype=torch.bfloat16)
    block_out = torch.randn(t, c, device="npu", dtype=torch.bfloat16)
    mhc_nw = torch.ones(4 * c, device="npu", dtype=torch.float32)
    phi_fused = torch.randn(4 * c, 24, device="npu", dtype=torch.float32) * 0.01
    alpha = torch.tensor([0.1], device="npu", dtype=torch.float32)
    bias4 = torch.zeros(4, device="npu", dtype=torch.float32)
    bias44 = torch.zeros(4, 4, device="npu", dtype=torch.float32)
    proj_w = torch.randn(24, 4 * c, device="npu", dtype=torch.float32) * 0.01
    bias24 = torch.randn(24, device="npu", dtype=torch.float32) * 0.1
    out_nw = torch.randn(c, device="npu", dtype=torch.float32)
    mod_ids = torch.zeros(t, device="npu", dtype=torch.int64)
    h_post = torch.randn(t, 4, device="npu", dtype=torch.float32)
    h_res = torch.randn(t, 4, 4, device="npu", dtype=torch.float32)

    class _TrapKernel:
        def __getitem__(self, grid):
            raise AssertionError(f"NPU Triton kernel must not launch (grid={grid})")

    def _run_all_ops():
        xn1, _, _ = magi2_kernels.magi2_mhc_pre_norm_fused_op(streams, mhc_nw, phi_fused, alpha, bias4, 0.5, 1e-6, out_nw, 1e-6, mod_ids, 1, 1)
        o1 = magi2_kernels.magi2_mhc_sinkhorn_mix_output_op(streams, block_out, h_post, h_res, alpha, bias4, alpha, bias44, 0.5, 4, 1e-6)
        xn2, _, _ = magi2_kernels.magi2_v2_mhc_pre_norm_fused_op(streams, proj_w, bias24, 1e-6, out_nw, 1e-6, mod_ids, 1, 1)
        o2 = magi2_kernels.mix_residual_streams(streams, block_out, h_post, h_res, 4, 1e-6)
        assert xn1.shape == (t, c) and xn2.shape == (t, c) and o1.shape == streams.shape and o2.shape == streams.shape

    # 1. FRACTAL_NZ (format 29) falls back to eager cleanly.
    with (
        torch.no_grad(),
        patch.object(torch_npu, "get_npu_format", return_value=29),
        patch.object(npu_mhc, "_mhc_inv_rms_npu_kernel", _TrapKernel()),
        patch.object(npu_mhc, "_mhc_pre_mix_rmsnorm_npu_kernel", _TrapKernel()),
        patch.object(npu_mhc, "_mhc_post_mix_npu_kernel", _TrapKernel()),
    ):
        assert not npu_mhc.can_use_npu_mhc(streams)
        _run_all_ops()

    # 2. torch.compiler.is_compiling() bypasses NPU Triton cleanly.
    with (
        torch.no_grad(),
        patch("torch.compiler.is_compiling", return_value=True),
        patch.object(npu_mhc, "_mhc_inv_rms_npu_kernel", _TrapKernel()),
        patch.object(npu_mhc, "_mhc_pre_mix_rmsnorm_npu_kernel", _TrapKernel()),
        patch.object(npu_mhc, "_mhc_post_mix_npu_kernel", _TrapKernel()),
    ):
        assert not npu_mhc.can_use_npu_mhc(streams)
        _run_all_ops()

    # 3. Autograd enabled bypasses NPU Triton cleanly.
    with (
        torch.enable_grad(),
        patch.object(npu_mhc, "_mhc_inv_rms_npu_kernel", _TrapKernel()),
        patch.object(npu_mhc, "_mhc_pre_mix_rmsnorm_npu_kernel", _TrapKernel()),
        patch.object(npu_mhc, "_mhc_post_mix_npu_kernel", _TrapKernel()),
    ):
        assert not npu_mhc.can_use_npu_mhc(streams)
        _run_all_ops()

    # 4. Runtime MAGI2_MHC_TRITON=0 disables NPU Triton cleanly.
    monkeypatch.setenv("MAGI2_MHC_TRITON", "0")
    with (
        torch.no_grad(),
        patch.object(npu_mhc, "_mhc_inv_rms_npu_kernel", _TrapKernel()),
        patch.object(npu_mhc, "_mhc_pre_mix_rmsnorm_npu_kernel", _TrapKernel()),
        patch.object(npu_mhc, "_mhc_post_mix_npu_kernel", _TrapKernel()),
    ):
        assert not ascend_kernels._npu_mhc_enabled()
        _run_all_ops()
