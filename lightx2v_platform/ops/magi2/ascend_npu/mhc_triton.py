# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU persistent-grid Triton fast paths for MAGI-2 v1 & v2 mHC ops.

Avoids the large ``[T, 4*C]`` FP32 RMSNorm intermediates of the eager fallback
(saving ~4.8 GiB at T=16384, C=6144) and avoids the MLIR/UB compilation failure
(``PlanMemory Traverse IR Failed`` on Ascend 910B) and 65535 1D grid limit of
the CUDA-oriented mHC Triton kernels.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch.utils.weak import WeakTensorKeyDictionary

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional Triton dependency
    triton = None
    tl = None

# Plain Ascend NPU storage formats safe for raw Triton pointer access (NCHW / ND / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_NPU_VECTORCORE_CACHE: dict[int, int] = {}
_NPU_V1_W_PHI_CACHE: WeakTensorKeyDictionary = WeakTensorKeyDictionary()
_NPU_V2_W_HILO_CACHE: WeakTensorKeyDictionary = WeakTensorKeyDictionary()


def _is_plain_npu_nd(*tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return False
    try:
        import torch_npu
    except ImportError:
        return False
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if get_fmt is None:
        return False
    for t in tensors:
        if t.layout != torch.strided or t.is_meta:
            return False
        if get_fmt(t) not in _PLAIN_NPU_FORMATS:
            return False
    return True


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 40)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 40


def _npu_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def clear_npu_mhc_caches() -> None:
    """Release cached NPU-packed mHC projection weights."""
    _NPU_V1_W_PHI_CACHE.clear()
    _NPU_V2_W_HILO_CACHE.clear()


def _tensor_version(t: torch.Tensor) -> int | None:
    if t.is_inference():
        return None
    try:
        return int(t._version)
    except RuntimeError:
        return None


def can_use_npu_mhc(
    streams: torch.Tensor,
    *extra_tensors: torch.Tensor,
    require_bf16: bool = True,
) -> bool:
    """Return True when Ascend NPU Triton mHC fast path can safely run."""
    if triton is None or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if not isinstance(streams, torch.Tensor) or streams.device.type != "npu" or streams.ndim != 3 or streams.shape[1] != 4 or streams.shape[0] <= 0 or streams.shape[2] <= 0:
        return False
    if require_bf16 and streams.dtype != torch.bfloat16:
        return False
    if not require_bf16 and streams.dtype not in (torch.bfloat16, torch.float16):
        return False
    dev = streams.device
    for t in extra_tensors:
        if not isinstance(t, torch.Tensor) or t.device != dev:
            return False
    return _is_plain_npu_nd(streams, *extra_tensors)


if triton is not None:

    @triton.jit(do_not_specialize=["tokens", "num_programs"])
    def _mhc_inv_rms_npu_kernel(
        streams_ptr,
        inv_rms_ptr,
        tokens,
        eps,
        num_programs,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tok64 = tokens.to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        t = pid
        while t < tok64:
            base = streams_ptr + t * K
            ss = tl.zeros([BLOCK_K], dtype=tl.float32)
            k0 = 0
            while k0 < K:
                cols = k0 + offs
                mask = cols < K
                x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
                ss += x * x
                k0 += BLOCK_K
            inv = tl.rsqrt(tl.sum(ss, axis=0) * (1.0 / K) + eps)
            tl.store(inv_rms_ptr + t, inv)
            t += num_programs

    @triton.jit(do_not_specialize=["tokens", "num_programs"])
    def _mhc_pre_mix_rmsnorm_npu_kernel(
        streams_ptr,
        gate_ptr,
        w_ptr,
        ids_ptr,
        out_ptr,
        tokens,
        eps,
        num_programs,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        OUT_MOD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tok64 = tokens.to(tl.int64)
        c_offs = tl.arange(0, BLOCK_C)
        t = pid
        while t < tok64:
            g0 = tl.load(gate_ptr + t * 4 + 0).to(tl.bfloat16).to(tl.float32)
            g1 = tl.load(gate_ptr + t * 4 + 1).to(tl.bfloat16).to(tl.float32)
            g2 = tl.load(gate_ptr + t * 4 + 2).to(tl.bfloat16).to(tl.float32)
            g3 = tl.load(gate_ptr + t * 4 + 3).to(tl.bfloat16).to(tl.float32)
            s_base = streams_ptr + t * (4 * C)
            ss = tl.zeros([BLOCK_C], dtype=tl.float32)
            st = 0
            while st < C:
                cols = st + c_offs
                mask = cols < C
                x = (
                    (
                        g0 * tl.load(s_base + 0 * C + cols, mask=mask, other=0.0).to(tl.float32)
                        + g1 * tl.load(s_base + 1 * C + cols, mask=mask, other=0.0).to(tl.float32)
                        + g2 * tl.load(s_base + 2 * C + cols, mask=mask, other=0.0).to(tl.float32)
                        + g3 * tl.load(s_base + 3 * C + cols, mask=mask, other=0.0).to(tl.float32)
                    )
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                ss += x * x
                st += BLOCK_C
            rstd = tl.rsqrt(tl.sum(ss, axis=0) / C + eps)
            w_base = w_ptr + (tl.load(ids_ptr + t).to(tl.int64) * C if OUT_MOD > 1 else 0)
            o_base = out_ptr + t * C
            st = 0
            while st < C:
                cols = st + c_offs
                mask = cols < C
                x = (
                    (
                        g0 * tl.load(s_base + 0 * C + cols, mask=mask, other=0.0).to(tl.float32)
                        + g1 * tl.load(s_base + 1 * C + cols, mask=mask, other=0.0).to(tl.float32)
                        + g2 * tl.load(s_base + 2 * C + cols, mask=mask, other=0.0).to(tl.float32)
                        + g3 * tl.load(s_base + 3 * C + cols, mask=mask, other=0.0).to(tl.float32)
                    )
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                w = tl.load(w_base + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(o_base + cols, (x * rstd * w).to(tl.bfloat16), mask=mask)
                st += BLOCK_C
            t += num_programs

    @triton.jit(do_not_specialize=["tokens", "num_programs"])
    def _mhc_post_mix_npu_kernel(
        streams_ptr,
        y_ptr,
        post_ptr,
        mix_ptr,
        out_ptr,
        tokens,
        num_programs,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NUM_C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        total = tokens.to(tl.int64) * NUM_C
        c_offs = tl.arange(0, BLOCK_C)
        idx = pid
        while idx < total:
            t = idx // NUM_C
            ci = (idx % NUM_C).to(tl.int32)
            cols = ci * BLOCK_C + c_offs
            mask = cols < C
            s_base = streams_ptr + t * (4 * C)
            o_base = out_ptr + t * (4 * C)
            s0 = tl.load(s_base + 0 * C + cols, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(s_base + 1 * C + cols, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(s_base + 2 * C + cols, mask=mask, other=0.0).to(tl.float32)
            s3 = tl.load(s_base + 3 * C + cols, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(y_ptr + t * C + cols, mask=mask, other=0.0).to(tl.float32)
            m_base = mix_ptr + t * 16
            p_base = post_ptr + t * 4
            for i in tl.static_range(4):
                m0 = tl.load(m_base + i * 4 + 0).to(tl.float32)
                m1 = tl.load(m_base + i * 4 + 1).to(tl.float32)
                m2 = tl.load(m_base + i * 4 + 2).to(tl.float32)
                m3 = tl.load(m_base + i * 4 + 3).to(tl.float32)
                pi = tl.load(p_base + i).to(tl.float32)
                acc = m0 * s0 + m1 * s1 + m2 * s2 + m3 * s3 + pi * y
                tl.store(o_base + i * C + cols, acc.to(out_ptr.dtype.element_ty), mask=mask)
            idx += num_programs


def _get_npu_v1_w_phi(
    norm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    num_modality: int,
    *,
    capturing: bool = False,
) -> torch.Tensor:
    k_dim, _ = phi_fused.shape
    nw_ver = _tensor_version(norm_weight)
    phi_ver = _tensor_version(phi_fused)
    cacheable = not capturing and nw_ver is not None and phi_ver is not None
    key = (
        norm_weight.data_ptr(),
        nw_ver,
        tuple(norm_weight.shape),
        tuple(norm_weight.stride()),
        norm_weight.dtype,
        phi_fused.data_ptr(),
        phi_ver,
        tuple(phi_fused.shape),
        tuple(phi_fused.stride()),
        phi_fused.dtype,
        num_modality,
        phi_fused.device,
    )
    if cacheable:
        cached = _NPU_V1_W_PHI_CACHE.get(phi_fused)
        if cached is not None and cached[0] == key:
            return cached[1]
    nw = norm_weight.float().reshape(num_modality, k_dim)
    phi_f = phi_fused.float()
    w_bf16 = (nw.unsqueeze(-1) * phi_f.unsqueeze(0)).bfloat16().contiguous()
    if cacheable:
        _NPU_V1_W_PHI_CACHE[phi_fused] = (key, w_bf16)
    return w_bf16


def _get_npu_v2_w_hilo(
    proj_weight: torch.Tensor,
    num_modality: int,
    *,
    capturing: bool = False,
) -> torch.Tensor:
    """Pack FP32 mHC proj weight [M*24, K] -> [M, K, 48] BF16 (hi || lo) for single-read GEMM.

    Note: ``torch.matmul`` on BF16 inputs returns BF16 outputs on Ascend Cube
    units (so the final projection is BF16-rounded while the hi||lo split still
    reduces K-accumulation cancellation error).
    """
    total_out, k_dim = proj_weight.shape
    n_cols = total_out // num_modality
    w_ver = _tensor_version(proj_weight)
    cacheable = not capturing and w_ver is not None
    key = (
        proj_weight.data_ptr(),
        w_ver,
        tuple(proj_weight.shape),
        tuple(proj_weight.stride()),
        proj_weight.dtype,
        num_modality,
        proj_weight.device,
    )
    if cacheable:
        cached = _NPU_V2_W_HILO_CACHE.get(proj_weight)
        if cached is not None and cached[0] == key:
            return cached[1]
    w_t = proj_weight.float().reshape(num_modality, n_cols, k_dim).transpose(1, 2)
    hi = w_t.bfloat16()
    lo = (w_t - hi.float()).bfloat16()
    w_hilo = torch.cat([hi, lo], dim=-1).contiguous()
    if cacheable:
        _NPU_V2_W_HILO_CACHE[proj_weight] = (key, w_hilo)
    return w_hilo


def _compute_inv_rms_npu(streams_contig: torch.Tensor, eps: float) -> torch.Tensor:
    tokens, num_stream, hidden = streams_contig.shape
    k_dim = num_stream * hidden
    dev_idx = _npu_device_index(streams_contig.device)
    inv_rms = torch.empty((tokens,), dtype=torch.float32, device=streams_contig.device)
    block_k = min(4096, max(16, triton.next_power_of_2(k_dim)))
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, tokens, 65535)
    with torch.npu.device(dev_idx):
        _mhc_inv_rms_npu_kernel[(num_programs,)](
            streams_contig,
            inv_rms,
            tokens,
            float(eps),
            num_programs,
            K=k_dim,
            BLOCK_K=block_k,
        )
    return inv_rms


def _launch_pre_mix_rmsnorm_npu(
    streams_contig: torch.Tensor,
    gate_f32: torch.Tensor,
    out_norm_weight: torch.Tensor,
    modality_ids: torch.Tensor,
    out_norm_eps: float,
    out_num_modality: int,
) -> torch.Tensor:
    tokens, _, hidden = streams_contig.shape
    dev_idx = _npu_device_index(streams_contig.device)
    x_norm = torch.empty((tokens, hidden), dtype=streams_contig.dtype, device=streams_contig.device)
    block_c = min(2048, max(16, triton.next_power_of_2(hidden)))
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, tokens, 65535)
    with torch.npu.device(dev_idx):
        _mhc_pre_mix_rmsnorm_npu_kernel[(num_programs,)](
            streams_contig,
            gate_f32.contiguous(),
            out_norm_weight.contiguous(),
            modality_ids.contiguous(),
            x_norm,
            tokens,
            float(out_norm_eps),
            num_programs,
            C=hidden,
            BLOCK_C=block_c,
            OUT_MOD=out_num_modality,
        )
    return x_norm


def _launch_post_mix_npu(
    streams_contig: torch.Tensor,
    block_out_contig: torch.Tensor,
    post_f32: torch.Tensor,
    res_f32: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    tokens, _, hidden = streams_contig.shape
    dev_idx = _npu_device_index(streams_contig.device)
    out = streams_contig if inplace else torch.empty_like(streams_contig)
    block_c = min(2048, max(16, triton.next_power_of_2(hidden)))
    num_c = triton.cdiv(hidden, block_c)
    num_programs = min(_npu_num_vectorcore(dev_idx) * 8, tokens * num_c, 65535)
    with torch.npu.device(dev_idx):
        _mhc_post_mix_npu_kernel[(num_programs,)](
            streams_contig,
            block_out_contig,
            post_f32.contiguous(),
            res_f32.contiguous(),
            out,
            tokens,
            num_programs,
            C=hidden,
            BLOCK_C=block_c,
            NUM_C=num_c,
        )
    return out


def magi2_mhc_pre_norm_fused_npu(
    streams: torch.Tensor,
    mhc_norm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    matmul_scale: float,
    mhc_eps: float,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float,
    modality_ids: torch.Tensor,
    mhc_num_modality: int,
    out_num_modality: int,
    *,
    modality_runs_fn: Callable[[torch.Tensor], list[tuple[int, int, int]]],
    capturing: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ascend NPU fused mHC v1 pre-norm using ``(streams @ W) * inv_rms`` + persistent Triton."""
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    streams_c = streams if streams.is_contiguous() else streams.contiguous()
    w_bf16 = _get_npu_v1_w_phi(mhc_norm_weight, phi_fused, mhc_num_modality, capturing=capturing)
    flat_bf16 = streams_c.reshape(tokens, k_dim)
    n_cols = phi_fused.shape[1]
    if mhc_num_modality == 1:
        raw = torch.matmul(flat_bf16, w_bf16[0]).float()
    else:
        raw = torch.empty((tokens, n_cols), dtype=torch.float32, device=streams_c.device)
        for start, count, mod in modality_runs_fn(modality_ids):
            raw[start : start + count] = torch.matmul(flat_bf16[start : start + count], w_bf16[mod]).float()
    inv_rms = _compute_inv_rms_npu(streams_c, mhc_eps)
    fused = raw * inv_rms.unsqueeze(-1)
    h_pre, h_post, h_res = torch.split(fused, [num_stream, num_stream, num_stream * num_stream], dim=-1)
    gate = torch.sigmoid(alpha_pre.float() * matmul_scale * h_pre + bias_pre.float())
    x_norm = _launch_pre_mix_rmsnorm_npu(streams_c, gate, out_norm_weight, modality_ids, out_norm_eps, out_num_modality)
    return (
        x_norm,
        h_post.clone(memory_format=torch.contiguous_format),
        h_res.clone(memory_format=torch.contiguous_format).view(tokens, num_stream, num_stream),
    )


def magi2_mhc_sinkhorn_mix_output_npu(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    matmul_scale: float,
    sinkhorn_iters: int,
    eps: float,
) -> torch.Tensor:
    """Ascend NPU mHC v1 Sinkhorn + persistent Triton 4-stream post-mix."""
    streams_c = streams if streams.is_contiguous() else streams.contiguous()
    block_out_c = block_out if block_out.is_contiguous() else block_out.contiguous()
    post = 2.0 * torch.sigmoid(alpha_post.float() * matmul_scale * h_post.float() + bias_post.float())
    h = alpha_res.float() * matmul_scale * h_res.float() + bias_res.float()
    m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(sinkhorn_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    post = post.to(streams_c.dtype).float()
    m = m.to(streams_c.dtype).float()
    return _launch_post_mix_npu(streams_c, block_out_c, post, m, inplace=False)


def magi2_v2_mhc_pre_norm_fused_npu(
    streams: torch.Tensor,
    proj_weight: torch.Tensor,
    bias: torch.Tensor,
    mhc_eps: float,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float,
    modality_ids: torch.Tensor,
    mhc_num_modality: int,
    out_num_modality: int,
    *,
    modality_runs_fn: Callable[[torch.Tensor], list[tuple[int, int, int]]],
    capturing: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ascend NPU fused mHC v2 pre-norm with single-read hi||lo BF16 projection + persistent Triton."""
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    streams_c = streams if streams.is_contiguous() else streams.contiguous()
    w_hilo = _get_npu_v2_w_hilo(proj_weight, mhc_num_modality, capturing=capturing)
    n_cols = proj_weight.shape[0] // mhc_num_modality
    flat_bf16 = streams_c.reshape(tokens, k_dim)
    if mhc_num_modality == 1:
        proj_2 = torch.matmul(flat_bf16, w_hilo[0])
        raw = proj_2[:, :n_cols].float() + proj_2[:, n_cols:].float()
    else:
        raw = torch.empty((tokens, n_cols), dtype=torch.float32, device=streams_c.device)
        for start, count, mod in modality_runs_fn(modality_ids):
            proj_2 = torch.matmul(flat_bf16[start : start + count], w_hilo[mod])
            raw[start : start + count] = proj_2[:, :n_cols].float() + proj_2[:, n_cols:].float()
    inv_rms = _compute_inv_rms_npu(streams_c, mhc_eps)
    fused = raw * inv_rms.unsqueeze(-1) + bias.float()
    h_pre, h_post, h_res = torch.split(fused, [num_stream, num_stream, num_stream * num_stream], dim=-1)
    gate = torch.sigmoid(h_pre)
    x_norm = _launch_pre_mix_rmsnorm_npu(streams_c, gate, out_norm_weight, modality_ids, out_norm_eps, out_num_modality)
    return (
        x_norm,
        h_post.clone(memory_format=torch.contiguous_format),
        h_res.clone(memory_format=torch.contiguous_format).view(tokens, num_stream, num_stream),
    )


def magi2_v2_mhc_sinkhorn_mix_output_npu(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    sinkhorn_iters: int,
    eps: float,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Ascend NPU mHC v2 row-softmax Sinkhorn + persistent Triton 4-stream post-mix."""
    tokens, num_stream, _ = streams.shape
    streams_c = streams if streams.is_contiguous() else streams.contiguous()
    block_out_c = block_out if block_out.is_contiguous() else block_out.contiguous()
    shares_storage = streams_c.untyped_storage().data_ptr() == block_out_c.untyped_storage().data_ptr()
    can_inplace = inplace and streams.is_contiguous() and not shares_storage
    post = (2.0 * torch.sigmoid(h_post.float())).to(streams_c.dtype).float()
    m = torch.softmax(h_res.float().reshape(tokens, num_stream, num_stream), dim=-1) + eps
    for _ in range(sinkhorn_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    m = m.to(streams_c.dtype).float()
    out = _launch_post_mix_npu(streams_c, block_out_c, post, m, inplace=can_inplace)
    if inplace and not can_inplace:
        streams.copy_(out)
        return streams
    return out
