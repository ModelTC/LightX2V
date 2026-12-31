# SPDX-License-Identifier: Apache-2.0
"""Fused Ascend NPU Triton kernels for MAGI-2 DiT SwiGLU7 and Ulysses SP OutGate.

Replaces the multi-op eager FP32 PyTorch fallbacks in ``magi2/kernels.py`` on Ascend NPU
(950PR A5 and 910B4 A2):
- ``magi2_swiglu7_interleaved_npu``: contiguous ``2 * BLOCK_C`` load + ``tl.split``
  (avoids stride-2 scalarization on Ascend 910B ``triton 3.2.0``).
- ``magi2_unpack_out_gate_npu``: contiguous 3D ``(BLOCK_T, BLOCK_H, D)`` + 2D
  ``(BLOCK_T, BLOCK_H)`` gate load/store (avoids 1D strided gate scalarization on 910B).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

try:
    import torch_npu
except ImportError:
    torch_npu = None

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Plain NPU tensor formats safe for raw Triton pointer access (ND / NCHW / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_NPU_GRID = 65535
_NPU_ARCH_CACHE: dict[int, bool] = {}
_TRITON_NPU_AVAILABLE: bool | None = None

SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0


def _has_triton_npu_backend() -> bool:
    global _TRITON_NPU_AVAILABLE
    if _TRITON_NPU_AVAILABLE is not None:
        return _TRITON_NPU_AVAILABLE
    if triton is None or torch_npu is None:
        _TRITON_NPU_AVAILABLE = False
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
        _TRITON_NPU_AVAILABLE = getattr(target, "backend", None) == "npu"
    except (RuntimeError, AttributeError):
        _TRITON_NPU_AVAILABLE = False
    return _TRITON_NPU_AVAILABLE


def _resolve_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def _is_ascend_950(dev_idx: int) -> bool:
    cached = _NPU_ARCH_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    is_950 = "950" in torch.npu.get_device_name(dev_idx)
    _NPU_ARCH_CACHE[dev_idx] = is_950
    return is_950


def _is_plain_npu_format(t: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(t)) in _PLAIN_NPU_FORMATS


def can_use_npu_triton(*tensors: torch.Tensor) -> bool:
    if not _has_triton_npu_backend():
        return False
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    ref_dev = None
    for t in tensors:
        if t.device.type != "npu":
            return False
        if t.dtype not in SUPPORTED_DTYPES:
            return False
        if ref_dev is None:
            ref_dev = t.device
        elif t.device != ref_dev:
            return False
        if not _is_plain_npu_format(t):
            return False
    return True


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _swiglu7_interleaved_npu_kernel(
        x_ptr,
        out_ptr,
        n_rows,
        half_cols: tl.constexpr,
        alpha,
        limit,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        c_blocks = tl.cdiv(half_cols, BLOCK_C)
        r_blocks = tl.cdiv(n_rows, BLOCK_R)
        tot_tiles = r_blocks * c_blocks
        full_cols64 = zero64 + (2 * half_cols)
        half_cols64 = zero64 + half_cols

        for tile in tl.range(pid, tot_tiles, num_progs):
            rb = tile // c_blocks
            cb = tile % c_blocks
            r_offs = rb * BLOCK_R + tl.arange(0, BLOCK_R)
            r_mask = r_offs < n_rows
            r64 = zero64 + r_offs
            c_offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
            c_mask = c_offs < half_cols
            in_c = cb * (2 * BLOCK_C) + tl.arange(0, 2 * BLOCK_C)
            in_mask = r_mask[:, None] & (in_c[None, :] < 2 * half_cols)
            xv = tl.load(
                x_ptr + r64[:, None] * full_cols64 + in_c[None, :],
                mask=in_mask,
                other=0.0,
            )
            g, u = tl.split(tl.reshape(xv, (BLOCK_R, BLOCK_C, 2)))
            g = tl.minimum(g.to(tl.float32), limit)
            u = tl.minimum(tl.maximum(u.to(tl.float32), -limit), limit)
            val = g * tl.sigmoid(alpha * g) * (u + 1.0)
            tl.store(
                out_ptr + r64[:, None] * half_cols64 + c_offs[None, :],
                val.to(out_ptr.dtype.element_ty),
                mask=r_mask[:, None] & c_mask[None, :],
            )

    @triton.jit(do_not_specialize=["T", "gate_stride_t"])
    def _unpack_out_gate_npu_kernel(
        recv_ptr,
        gate_ptr,
        out_ptr,
        T,
        gate_stride_t,
        sp_size: tl.constexpr,
        local_h: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_q: tl.constexpr = sp_size * local_h
        h_blocks_per_sp: tl.constexpr = (local_h + BLOCK_H - 1) // BLOCK_H
        sp_h_blocks: tl.constexpr = sp_size * h_blocks_per_sp
        t_tiles = tl.cdiv(T, BLOCK_T)
        tot = sp_h_blocks * t_tiles

        d = tl.arange(0, D)
        T64 = zero64 + T
        gs64 = zero64 + gate_stride_t
        local_h64 = zero64 + local_h
        num_q64 = zero64 + num_q
        D64 = zero64 + D

        for idx in tl.range(pid, tot, num_progs):
            tb = idx // sp_h_blocks
            sph = idx % sp_h_blocks
            sp_r = sph // h_blocks_per_sp
            hb = sph % h_blocks_per_sp

            t_offs = tb * BLOCK_T + tl.arange(0, BLOCK_T)
            t_mask = t_offs < T
            t64 = zero64 + t_offs

            lh_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
            lh_mask = lh_offs < local_h
            h_offs = sp_r * local_h + lh_offs

            # 2D contiguous gate load [BLOCK_T, BLOCK_H]
            g_mask = t_mask[:, None] & lh_mask[None, :]
            g = tl.load(
                gate_ptr + t64[:, None] * gs64 + h_offs[None, :],
                mask=g_mask,
                other=0.0,
            ).to(tl.float32)
            sig_g = tl.sigmoid(g)

            # 3D contiguous recv load & out store [BLOCK_T, BLOCK_H, D]
            x_mask = g_mask[:, :, None]
            recv_offs = (
                ((sp_r * T64 + t64[:, None, None]) * local_h64 + lh_offs[None, :, None]) * D64
                + d[None, None, :]
            )
            x = tl.load(recv_ptr + recv_offs, mask=x_mask, other=0.0).to(tl.float32)
            val = (x * sig_g[:, :, None]).to(out_ptr.dtype.element_ty)

            out_offs = (
                (t64[:, None, None] * num_q64 + h_offs[None, :, None]) * D64 + d[None, None, :]
            )
            tl.store(out_ptr + out_offs, val, mask=x_mask)

else:
    _swiglu7_interleaved_npu_kernel = None
    _unpack_out_gate_npu_kernel = None


def magi2_swiglu7_interleaved_npu(x: torch.Tensor) -> torch.Tensor:
    if not _has_triton_npu_backend():
        raise RuntimeError("triton-ascend and torch_npu are required for magi2_swiglu7_interleaved_npu")
    if x.ndim == 0 or x.shape[-1] % 2 != 0:
        raise ValueError(f"Expected >=1D tensor with even last dimension, got shape={tuple(x.shape)}")
    if x.numel() == 0:
        return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))
    if not x.is_contiguous():
        x = x.contiguous()
    half_cols = x.shape[-1] // 2
    n_rows = x.numel() // x.shape[-1]
    out = torch.empty((*x.shape[:-1], half_cols), dtype=x.dtype, device=x.device)
    dev_idx = _resolve_device_index(x.device)
    is_950 = _is_ascend_950(dev_idx)
    block_c = min(512, triton.next_power_of_2(half_cols))
    ub_elems = (8192 if is_950 else 4096) // (2 if x.dtype == torch.float32 else 1)
    block_r = max(1, min(8, ub_elems // (2 * block_c)))
    tot_tiles = triton.cdiv(n_rows, block_r) * triton.cdiv(half_cols, block_c)
    target_progs = 1024 if is_950 else 160
    grid = (min(_MAX_NPU_GRID, target_progs, tot_tiles),)
    with torch.npu.device(dev_idx):
        _swiglu7_interleaved_npu_kernel[grid](
            x,
            out,
            n_rows,
            half_cols=half_cols,
            alpha=SWIGLU7_ALPHA,
            limit=SWIGLU7_LIMIT,
            BLOCK_R=block_r,
            BLOCK_C=block_c,
        )
    return out


def magi2_unpack_out_gate_npu(recv_buf: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if not _has_triton_npu_backend():
        raise RuntimeError("triton-ascend and torch_npu are required for magi2_unpack_out_gate_npu")
    if recv_buf.ndim != 4:
        raise ValueError(f"Expected 4D recv_buf [sp, seq_local, local_h, D], got shape={tuple(recv_buf.shape)}")
    sp_size, seq_local, local_h, head_dim = recv_buf.shape
    num_q = sp_size * local_h
    if gate.ndim != 2 or gate.shape != (seq_local, num_q):
        raise ValueError(f"Expected 2D gate ({seq_local}, {num_q}), got shape={tuple(gate.shape)}")
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"Expected power-of-2 head_dim, got {head_dim}")
    res = torch.empty(
        (seq_local, num_q * head_dim),
        dtype=recv_buf.dtype,
        device=recv_buf.device,
    )
    if sp_size == 0 or seq_local == 0 or local_h == 0:
        return res
    if not recv_buf.is_contiguous():
        recv_buf = recv_buf.contiguous()
    if gate.stride(1) != 1:
        gate = gate.contiguous()
    dev_idx = _resolve_device_index(recv_buf.device)
    is_950 = _is_ascend_950(dev_idx)
    ub_elems = (8192 if is_950 else 4096) // (2 if recv_buf.dtype == torch.float32 else 1)
    block_h = min(8, triton.next_power_of_2(local_h))
    while block_h > 1 and block_h * head_dim > ub_elems:
        block_h //= 2
    block_t = max(1, min(8, ub_elems // (block_h * head_dim)))
    sp_h_blocks = sp_size * triton.cdiv(local_h, block_h)
    tot = sp_h_blocks * triton.cdiv(seq_local, block_t)
    target_progs = 1024 if is_950 else 160
    grid = (min(_MAX_NPU_GRID, target_progs, tot),)
    with torch.npu.device(dev_idx):
        _unpack_out_gate_npu_kernel[grid](
            recv_buf,
            gate,
            res,
            seq_local,
            gate.stride(0),
            sp_size=sp_size,
            local_h=local_h,
            D=head_dim,
            BLOCK_T=block_t,
            BLOCK_H=block_h,
        )
    return res
