"""Persistent bit-exact Ascend NPU Triton kernels for Ulysses QKV pre/post layout.

Replaces the multi-pass eager sequences in ``TorchUlyssesPrePost``:
- ``pack_qkv_fused``: fuses ``torch.stack((q, k, v), dim=2).permute(1, 0, 2, 3, 4).contiguous()``
  into a single persistent-grid kernel writing rank-major ``[W, S_local, 3, H_out, D]``
  directly from ``(q, k, v)`` (eliminating the full-size ``torch.stack`` intermediate buffer).
- ``unpack_qkv_aux``: fuses ``qkv.flatten(0, 1).unbind(1)`` + per-rank auxiliary head slicing +
  ``3x torch.cat`` into a single persistent-grid kernel writing contiguous ``(out_q, out_k, out_v)``
  directly for both self-attention (``aux_q`` present) and q-only cross-attention (``aux_q is None``).

Both paths use persistent grids (``grid <= 65535``), pure ``int64`` indexing, and unmasked
exact-divisor column tiles, preserving 100% ``torch.equal`` bit-identity across power-of-2
and non-power-of-2 shard head counts.
"""

from __future__ import annotations

import importlib.util
import os

import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

# Plain row-major Ascend NPU formats safe for raw Triton pointer access (NCHW / ND / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_NPU_VECTORCORE_CACHE: dict[int, int] = {}
_ASCEND_TRITON_AVAILABLE: bool | None = None


def _has_ascend_triton() -> bool:
    """Return True only when the installed Triton runtime provides an Ascend NPU backend."""
    global _ASCEND_TRITON_AVAILABLE
    if _ASCEND_TRITON_AVAILABLE is not None:
        return _ASCEND_TRITON_AVAILABLE
    if triton is None:
        _ASCEND_TRITON_AVAILABLE = False
        return False
    try:
        from triton.runtime import driver

        target = driver.active.get_current_target()
        backend = getattr(target, "backend", None)
        if backend:
            _ASCEND_TRITON_AVAILABLE = backend == "npu"
            return _ASCEND_TRITON_AVAILABLE
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    try:
        _ASCEND_TRITON_AVAILABLE = importlib.util.find_spec("triton.backends.ascend") is not None
    except (ImportError, ValueError, AttributeError):
        _ASCEND_TRITON_AVAILABLE = False
    return _ASCEND_TRITON_AVAILABLE


def _env_enabled() -> bool:
    return os.getenv("LIGHTX2V_NPU_ULYSSES_TRITON", "1") != "0"


def _is_plain_npu_nd(*tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling() or torch_npu is None:
        return False
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if get_fmt is None:
        return False
    for tensor in tensors:
        if tensor.layout != torch.strided or tensor.is_meta:
            return False
        if get_fmt(tensor) not in _PLAIN_NPU_FORMATS:
            return False
    return True


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        from triton.runtime import driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 40)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 40


def _pick_block_c(total_c: int, max_c: int) -> int | None:
    """Return the largest power-of-2 divisor of ``total_c`` <= ``max_c`` (at least 16)."""
    if total_c <= 0:
        return None
    block_c = min(max_c, total_c & -total_c)
    if block_c < 16:
        return None
    return block_c


def _tile_budget(dtype: torch.dtype) -> tuple[int, int]:
    """Return ``(max_block_c, elem_budget)`` sized safely for Ascend A2/A5 UB."""
    if dtype == torch.float32:
        return 1024, 2048
    return 2048, 4096


def _resolve_pack_plan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    world_size: int,
    head_index: int | None,
):
    if not _has_ascend_triton() or torch_npu is None or not _env_enabled() or torch.compiler.is_compiling():
        return None
    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and isinstance(world_size, int) and not isinstance(world_size, bool) and world_size > 0):
        return None
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return None
    if not (
        q.device.type == "npu"
        and k.device == q.device
        and v.device == q.device
        and q.ndim == 3
        and q.shape == k.shape == v.shape
        and q.numel() > 0
        and q.dtype in _SUPPORTED_DTYPES
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
    ):
        return None

    local_len, heads, hidden_dims = q.shape
    if heads <= 0 or heads % world_size != 0:
        return None
    head_stride = heads // world_size
    if head_index is None:
        shard_heads = head_stride
        head_offset = 0
    else:
        if not isinstance(head_index, int) or isinstance(head_index, bool) or not 0 <= head_index < head_stride:
            return None
        shard_heads = 1
        head_offset = head_index

    contig_shard = shard_heads == 1 or (q.stride(1) == hidden_dims and k.stride(1) == hidden_dims and v.stride(1) == hidden_dims)
    max_c, elem_budget = _tile_budget(q.dtype)
    tile_axis = shard_heads * hidden_dims if contig_shard else hidden_dims
    block_c = _pick_block_c(tile_axis, max_c)
    if block_c is None:
        return None

    if not _is_plain_npu_nd(q, k, v):
        return None

    block_s = max(1, min(16, elem_budget // block_c))
    return (local_len, shard_heads, head_stride, head_offset, hidden_dims, block_s, block_c, contig_shard)


def _resolve_unpack_aux_plan(
    qkv: torch.Tensor,
    aux_q: torch.Tensor | None,
    aux_k: torch.Tensor | None,
    aux_v: torch.Tensor | None,
    rank: int,
    world_size: int,
    aux_first: bool,
    head_index: int | None,
):
    if not _has_ascend_triton() or torch_npu is None or not _env_enabled() or torch.compiler.is_compiling():
        return None
    if not (
        isinstance(qkv, torch.Tensor)
        and isinstance(aux_k, torch.Tensor)
        and isinstance(aux_v, torch.Tensor)
        and (aux_q is None or isinstance(aux_q, torch.Tensor))
        and isinstance(world_size, int)
        and not isinstance(world_size, bool)
        and isinstance(rank, int)
        and not isinstance(rank, bool)
        and world_size > 0
        and 0 <= rank < world_size
    ):
        return None
    if torch.is_grad_enabled() and (qkv.requires_grad or aux_k.requires_grad or aux_v.requires_grad or (aux_q is not None and aux_q.requires_grad)):
        return None
    if not (qkv.device.type == "npu" and qkv.ndim == 5 and qkv.is_contiguous() and qkv.shape[0] == world_size and qkv.shape[2] == 3 and qkv.numel() > 0 and qkv.dtype in _SUPPORTED_DTYPES):
        return None

    _, local_len, _, shard_heads, hidden_dims = qkv.shape
    if aux_k.ndim != 3 or aux_v.ndim != 3 or aux_k.shape != aux_v.shape:
        return None
    aux_len, full_heads, aux_dims = aux_k.shape
    if aux_len <= 0 or aux_dims != hidden_dims or full_heads <= 0 or full_heads % world_size != 0:
        return None

    local_heads = full_heads // world_size
    if head_index is None:
        if shard_heads != local_heads:
            return None
        aux_head_offset = rank * local_heads
    else:
        if not isinstance(head_index, int) or isinstance(head_index, bool) or not 0 <= head_index < local_heads:
            return None
        if shard_heads != 1:
            return None
        aux_head_offset = rank * local_heads + head_index

    q_only = aux_q is None
    if not (aux_k.device == qkv.device and aux_v.device == qkv.device and aux_k.dtype == qkv.dtype and aux_v.dtype == qkv.dtype and aux_k.stride(-1) == 1 and aux_v.stride(-1) == 1):
        return None
    if not q_only:
        if not (aux_q.shape == aux_k.shape and aux_q.device == qkv.device and aux_q.dtype == qkv.dtype and aux_q.stride(-1) == 1):
            return None

    if q_only:
        contig_aux_shard = shard_heads == 1 or (aux_k.stride(1) == hidden_dims and aux_v.stride(1) == hidden_dims)
    else:
        contig_aux_shard = shard_heads == 1 or (aux_q.stride(1) == hidden_dims and aux_k.stride(1) == hidden_dims and aux_v.stride(1) == hidden_dims)

    max_c, elem_budget = _tile_budget(qkv.dtype)
    tile_axis = shard_heads * hidden_dims if contig_aux_shard else hidden_dims
    block_c = _pick_block_c(tile_axis, max_c)
    if block_c is None:
        return None

    tensors_to_check = (qkv, aux_k, aux_v) if q_only else (qkv, aux_q, aux_k, aux_v)
    if not _is_plain_npu_nd(*tensors_to_check):
        return None

    block_s = max(1, min(16, elem_budget // block_c))
    main_global_len = world_size * local_len
    return (
        main_global_len,
        aux_len,
        shard_heads,
        hidden_dims,
        aux_head_offset,
        q_only,
        bool(aux_first),
        block_s,
        block_c,
        contig_aux_shard,
    )


def can_use_ulysses_pack_qkv_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    world_size: int,
    head_index: int | None = None,
) -> bool:
    """Whether Ascend NPU Triton fast path can execute fused Ulysses QKV packing bit-exactly."""
    return _resolve_pack_plan(q, k, v, world_size, head_index) is not None


def can_use_ulysses_unpack_qkv_aux_npu(
    qkv: torch.Tensor,
    aux_q: torch.Tensor | None,
    aux_k: torch.Tensor | None,
    aux_v: torch.Tensor | None,
    rank: int,
    world_size: int,
    aux_first: bool,
    head_index: int | None = None,
) -> bool:
    """Whether Ascend NPU Triton fast path can execute fused Ulysses QKV+aux unpacking bit-exactly."""
    return _resolve_unpack_aux_plan(qkv, aux_q, aux_k, aux_v, rank, world_size, aux_first, head_index) is not None


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "local_len",
            "head_offset",
            "q_s0",
            "q_s1",
            "k_s0",
            "k_s1",
            "v_s0",
            "v_s1",
            "num_programs",
        ]
    )
    def _qkv_pre_fused_npu_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        local_len,
        head_offset,
        q_s0,
        q_s1,
        k_s0,
        k_s1,
        v_s0,
        v_s1,
        num_programs,
        WORLD_SIZE: tl.constexpr,
        SHARD_HEADS: tl.constexpr,
        HEAD_STRIDE: tl.constexpr,
        D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
        CONTIG_SHARD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        ll64 = local_len.to(tl.int64)
        ho64 = head_offset.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        qs0 = q_s0.to(tl.int64)
        qs1 = q_s1.to(tl.int64)
        ks0 = k_s0.to(tl.int64)
        ks1 = k_s1.to(tl.int64)
        vs0 = v_s0.to(tl.int64)
        vs1 = v_s1.to(tl.int64)

        SH_D: tl.constexpr = SHARD_HEADS * D
        s_blocks = tl.cdiv(ll64, BLOCK_S)
        total_tasks = WORLD_SIZE * s_blocks
        s_offs = tl.arange(0, BLOCK_S)
        c_offs = tl.arange(0, BLOCK_C)

        task = pid
        while task < total_tasks:
            rank = task // s_blocks
            sb = task % s_blocks
            s_idx = sb * BLOCK_S + s_offs
            smask = s_idx < ll64
            m2 = smask[:, None]

            dst_rank_base = out_ptr + rank * (ll64 * 3 * SH_D)
            src_head_base = ho64 + rank * HEAD_STRIDE

            if CONTIG_SHARD:
                for c_tile in range(0, SH_D, BLOCK_C):
                    c_idx = c_tile + c_offs
                    q_off = s_idx[:, None] * qs0 + src_head_base * qs1 + c_idx[None, :]
                    k_off = s_idx[:, None] * ks0 + src_head_base * ks1 + c_idx[None, :]
                    v_off = s_idx[:, None] * vs0 + src_head_base * vs1 + c_idx[None, :]
                    dst_off = s_idx[:, None] * (3 * SH_D) + c_idx[None, :]
                    qv = tl.load(q_ptr + q_off, mask=m2, other=0.0)
                    kv = tl.load(k_ptr + k_off, mask=m2, other=0.0)
                    vv = tl.load(v_ptr + v_off, mask=m2, other=0.0)
                    tl.store(dst_rank_base + dst_off, qv, mask=m2)
                    tl.store(dst_rank_base + SH_D + dst_off, kv, mask=m2)
                    tl.store(dst_rank_base + 2 * SH_D + dst_off, vv, mask=m2)
            else:
                for h in range(0, SHARD_HEADS):
                    src_h = src_head_base + h
                    for d_tile in range(0, D, BLOCK_C):
                        d_idx = d_tile + c_offs
                        q_off = s_idx[:, None] * qs0 + src_h * qs1 + d_idx[None, :]
                        k_off = s_idx[:, None] * ks0 + src_h * ks1 + d_idx[None, :]
                        v_off = s_idx[:, None] * vs0 + src_h * vs1 + d_idx[None, :]
                        dst_off = s_idx[:, None] * (3 * SH_D) + h * D + d_idx[None, :]
                        qv = tl.load(q_ptr + q_off, mask=m2, other=0.0)
                        kv = tl.load(k_ptr + k_off, mask=m2, other=0.0)
                        vv = tl.load(v_ptr + v_off, mask=m2, other=0.0)
                        tl.store(dst_rank_base + dst_off, qv, mask=m2)
                        tl.store(dst_rank_base + SH_D + dst_off, kv, mask=m2)
                        tl.store(dst_rank_base + 2 * SH_D + dst_off, vv, mask=m2)
            task += np64

    @triton.jit(
        do_not_specialize=[
            "main_global_len",
            "aux_len",
            "aux_head_offset",
            "aq_s0",
            "aq_s1",
            "ak_s0",
            "ak_s1",
            "av_s0",
            "av_s1",
            "num_programs",
        ]
    )
    def _qkv_post_aux_npu_kernel(
        qkv_ptr,
        aq_ptr,
        ak_ptr,
        av_ptr,
        oq_ptr,
        ok_ptr,
        ov_ptr,
        main_global_len,
        aux_len,
        aux_head_offset,
        aq_s0,
        aq_s1,
        ak_s0,
        ak_s1,
        av_s0,
        av_s1,
        num_programs,
        SHARD_HEADS: tl.constexpr,
        D: tl.constexpr,
        Q_ONLY: tl.constexpr,
        AUX_FIRST: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
        CONTIG_AUX_SHARD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        mg64 = main_global_len.to(tl.int64)
        al64 = aux_len.to(tl.int64)
        aho64 = aux_head_offset.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        aqs0 = aq_s0.to(tl.int64)
        aqs1 = aq_s1.to(tl.int64)
        aks0 = ak_s0.to(tl.int64)
        aks1 = ak_s1.to(tl.int64)
        avs0 = av_s0.to(tl.int64)
        avs1 = av_s1.to(tl.int64)

        SH_D: tl.constexpr = SHARD_HEADS * D
        main_blocks = tl.cdiv(mg64, BLOCK_S)
        aux_blocks = tl.cdiv(al64, BLOCK_S)
        total_tasks = main_blocks + aux_blocks
        s_offs = tl.arange(0, BLOCK_S)
        c_offs = tl.arange(0, BLOCK_C)

        zero64 = tl.full((), 0, tl.int64)
        kv_main_dst_s0 = al64 if AUX_FIRST else zero64
        q_main_dst_s0 = zero64 if Q_ONLY else kv_main_dst_s0
        aux_dst_s0 = zero64 if AUX_FIRST else mg64

        task = pid
        while task < total_tasks:
            if task < main_blocks:
                s_idx = task * BLOCK_S + s_offs
                smask = s_idx < mg64
                m2 = smask[:, None]
                q_dst_s = q_main_dst_s0 + s_idx
                kv_dst_s = kv_main_dst_s0 + s_idx
                for c_tile in range(0, SH_D, BLOCK_C):
                    c_idx = c_tile + c_offs
                    src_off = s_idx[:, None] * (3 * SH_D) + c_idx[None, :]
                    q_dst_off = q_dst_s[:, None] * SH_D + c_idx[None, :]
                    kv_dst_off = kv_dst_s[:, None] * SH_D + c_idx[None, :]
                    qv = tl.load(qkv_ptr + src_off, mask=m2, other=0.0)
                    kv = tl.load(qkv_ptr + SH_D + src_off, mask=m2, other=0.0)
                    vv = tl.load(qkv_ptr + 2 * SH_D + src_off, mask=m2, other=0.0)
                    tl.store(oq_ptr + q_dst_off, qv, mask=m2)
                    tl.store(ok_ptr + kv_dst_off, kv, mask=m2)
                    tl.store(ov_ptr + kv_dst_off, vv, mask=m2)
            else:
                ab = task - main_blocks
                s_idx = ab * BLOCK_S + s_offs
                smask = s_idx < al64
                m2 = smask[:, None]
                dst_s = aux_dst_s0 + s_idx
                if CONTIG_AUX_SHARD:
                    for c_tile in range(0, SH_D, BLOCK_C):
                        c_idx = c_tile + c_offs
                        dst_off = dst_s[:, None] * SH_D + c_idx[None, :]
                        if not Q_ONLY:
                            q_off = s_idx[:, None] * aqs0 + aho64 * aqs1 + c_idx[None, :]
                            tl.store(oq_ptr + dst_off, tl.load(aq_ptr + q_off, mask=m2, other=0.0), mask=m2)
                        k_off = s_idx[:, None] * aks0 + aho64 * aks1 + c_idx[None, :]
                        v_off = s_idx[:, None] * avs0 + aho64 * avs1 + c_idx[None, :]
                        tl.store(ok_ptr + dst_off, tl.load(ak_ptr + k_off, mask=m2, other=0.0), mask=m2)
                        tl.store(ov_ptr + dst_off, tl.load(av_ptr + v_off, mask=m2, other=0.0), mask=m2)
                else:
                    for h in range(0, SHARD_HEADS):
                        src_h = aho64 + h
                        for d_tile in range(0, D, BLOCK_C):
                            d_idx = d_tile + c_offs
                            dst_off = dst_s[:, None] * SH_D + h * D + d_idx[None, :]
                            if not Q_ONLY:
                                q_off = s_idx[:, None] * aqs0 + src_h * aqs1 + d_idx[None, :]
                                tl.store(oq_ptr + dst_off, tl.load(aq_ptr + q_off, mask=m2, other=0.0), mask=m2)
                            k_off = s_idx[:, None] * aks0 + src_h * aks1 + d_idx[None, :]
                            v_off = s_idx[:, None] * avs0 + src_h * avs1 + d_idx[None, :]
                            tl.store(ok_ptr + dst_off, tl.load(ak_ptr + k_off, mask=m2, other=0.0), mask=m2)
                            tl.store(ov_ptr + dst_off, tl.load(av_ptr + v_off, mask=m2, other=0.0), mask=m2)
            task += np64


def pack_qkv_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    world_size: int,
    head_index: int | None = None,
) -> torch.Tensor | None:
    """Pack ``[S_local, H, D]`` Q/K/V into rank-major ``[W, S_local, 3, H_out, D]`` on Ascend NPU."""
    plan = _resolve_pack_plan(q, k, v, world_size, head_index)
    if plan is None:
        return None
    local_len, shard_heads, head_stride, head_offset, hidden_dims, block_s, block_c, contig_shard = plan

    out = torch.empty((world_size, local_len, 3, shard_heads, hidden_dims), device=q.device, dtype=q.dtype)
    dev_idx = q.device.index if q.device.index is not None else torch.npu.current_device()
    total_tasks = world_size * triton.cdiv(local_len, block_s)
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, total_tasks, 65535)

    with torch.npu.device(dev_idx):
        _qkv_pre_fused_npu_kernel[(num_programs,)](
            q,
            k,
            v,
            out,
            local_len,
            head_offset,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            num_programs,
            WORLD_SIZE=world_size,
            SHARD_HEADS=shard_heads,
            HEAD_STRIDE=head_stride,
            D=hidden_dims,
            BLOCK_S=block_s,
            BLOCK_C=block_c,
            CONTIG_SHARD=contig_shard,
        )
    return out


def unpack_qkv_aux(
    qkv: torch.Tensor,
    aux_q: torch.Tensor | None,
    aux_k: torch.Tensor | None,
    aux_v: torch.Tensor | None,
    rank: int,
    world_size: int,
    aux_first: bool,
    head_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Unpack rank-major ``[W, S_local, 3, H_out, D]`` and join local auxiliary tokens on Ascend NPU."""
    plan = _resolve_unpack_aux_plan(qkv, aux_q, aux_k, aux_v, rank, world_size, aux_first, head_index)
    if plan is None:
        return None
    main_global_len, aux_len, shard_heads, hidden_dims, aux_head_offset, q_only, aux_first_flag, block_s, block_c, contig_aux_shard = plan

    q_len = main_global_len if q_only else (main_global_len + aux_len)
    kv_len = main_global_len + aux_len
    out_q = torch.empty((q_len, shard_heads, hidden_dims), device=qkv.device, dtype=qkv.dtype)
    out_k = torch.empty((kv_len, shard_heads, hidden_dims), device=qkv.device, dtype=qkv.dtype)
    out_v = torch.empty((kv_len, shard_heads, hidden_dims), device=qkv.device, dtype=qkv.dtype)

    aq_tensor = aux_k if q_only else aux_q
    aq_s0 = 0 if q_only else aux_q.stride(0)
    aq_s1 = 0 if q_only else aux_q.stride(1)

    dev_idx = qkv.device.index if qkv.device.index is not None else torch.npu.current_device()
    total_tasks = triton.cdiv(main_global_len, block_s) + triton.cdiv(aux_len, block_s)
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, total_tasks, 65535)

    with torch.npu.device(dev_idx):
        _qkv_post_aux_npu_kernel[(num_programs,)](
            qkv,
            aq_tensor,
            aux_k,
            aux_v,
            out_q,
            out_k,
            out_v,
            main_global_len,
            aux_len,
            aux_head_offset,
            aq_s0,
            aq_s1,
            aux_k.stride(0),
            aux_k.stride(1),
            aux_v.stride(0),
            aux_v.stride(1),
            num_programs,
            SHARD_HEADS=shard_heads,
            D=hidden_dims,
            Q_ONLY=q_only,
            AUX_FIRST=aux_first_flag,
            BLOCK_S=block_s,
            BLOCK_C=block_c,
            CONTIG_AUX_SHARD=contig_aux_shard,
        )
    return out_q, out_k, out_v
