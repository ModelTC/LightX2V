"""Fused MiniMax-H3 QKV normalization and RoPE kernels."""

import math

import torch

from lightx2v.utils.registry_factory import QKV_NORM_ROPE_REGISTER

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


if triton is not None:
    from lightx2v.common.ops.attn.kernels.ulysses_ipc import qkv_store_ptr, store_qk_with_v

    @triton.jit
    def _qk_norm_rope_kernel(
        q,
        k,
        qw,
        kw,
        cos,
        sin,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        ROTARY: tl.constexpr,
        Q_STRIDE: tl.constexpr,
        K_STRIDE: tl.constexpr,
        COS_STRIDE: tl.constexpr,
        SIN_STRIDE: tl.constexpr,
        Q_EPS: tl.constexpr,
        K_EPS: tl.constexpr,
        ROPE_DTYPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        q_out=None,
        k_out=None,
        v=None,
        staging=None,
        peer_ptrs=None,
        rank=0,
        rows=0,
        V_STRIDE: tl.constexpr = 0,
        GROUPS: tl.constexpr = 0,
        GROUP_HEADS: tl.constexpr = 0,
    ):
        # Path       Computation                            Destination
        # DiT        Q/K RMSNorm + RoPE                     q_out and k_out (may alias the inputs)
        # VAE        Unweighted Q/K RMSNorm + RoPE          Q and K in place, preserving their strides
        # DiT + IPC  Q/K RMSNorm + RoPE + QKV packing       IPC input buffers or local staging
        pid = tl.program_id(0)
        qk_id = tl.program_id(1)
        head_blocks = tl.cdiv(HEADS, BLOCK_H)
        token = (pid // head_blocks).to(tl.int64)
        head = (pid % head_blocks) * BLOCK_H + tl.arange(0, BLOCK_H)
        d = tl.arange(0, BLOCK_D)
        offset = head[:, None] * DIM + d[None, :]
        mask = (head[:, None] < HEADS) & (d[None, :] < DIM)
        if qk_id == 0:
            src, weight_ptr, eps = q + token * Q_STRIDE, qw, Q_EPS
        else:
            src, weight_ptr, eps = k + token * K_STRIDE, kw, K_EPS
        x = tl.load(src + offset, mask, 0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / DIM + eps)
        y = x * inv_rms[:, None]
        if qw is not None:
            y *= tl.load(weight_ptr + d, d < DIM, 0).to(tl.float32)[None, :]
        y = y.to(q.dtype.element_ty)

        partner = tl.where(d < ROTARY, (d + ROTARY // 2) % ROTARY, d)
        paired = tl.gather(y, tl.broadcast_to(partner[None, :], (BLOCK_H, BLOCK_D)), 1)
        c = tl.load(cos + token * COS_STRIDE + d, d < ROTARY, 0).to(ROPE_DTYPE)
        s = tl.load(sin + token * SIN_STRIDE + d, d < ROTARY, 0).to(ROPE_DTYPE)
        a = y.to(ROPE_DTYPE) * c[None, :]
        b = paired.to(ROPE_DTYPE) * s[None, :]
        rotated = tl.where(d[None, :] < ROTARY // 2, a - b, a + b)
        result = tl.where(d[None, :] < ROTARY, rotated, y)
        if v is not None:
            dst = qkv_store_ptr(staging, peer_ptrs, rank, token, head, d, rows, HEADS, DIM, GROUPS, GROUP_HEADS)
            store_qk_with_v(dst, qk_id, result, v + token * V_STRIDE + offset, mask, GROUP_HEADS, DIM)
            return
        if q_out is None:
            dst = src + offset
        else:
            dst = (q_out if qk_id == 0 else k_out) + token * HEADS * DIM + offset
        tl.store(dst, result, mask)


@torch.library.custom_op("lightx2v::minimax_h3_qk_norm_rope_out", mutates_args=("q_out", "k_out"))
def _qk_norm_rope_out(
    q: torch.Tensor,
    k: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    q_eps: float,
    k_eps: float,
    bf16_rope: bool,
) -> None:
    rope_dtype = tl.bfloat16 if bf16_rope else tl.float32
    _launch_norm_rope(q, k, qw, kw, cos, sin, q_eps, k_eps, rope_dtype, q_out=q_out, k_out=k_out)


def _launch_norm_rope(q, k, qw, kw, cos, sin, q_eps, k_eps, rope_dtype, **output_args):
    rows, heads, dim = q.shape
    if not rows:
        return
    block_heads = 16
    with torch.get_device_module(q.device).device(q.device):
        grid = (rows * triton.cdiv(heads, block_heads), 2)
        _qk_norm_rope_kernel[grid](
            q,
            k,
            qw,
            kw,
            cos,
            sin,
            HEADS=heads,
            DIM=dim,
            ROTARY=cos.shape[1],
            Q_STRIDE=q.stride(0),
            K_STRIDE=k.stride(0),
            COS_STRIDE=cos.stride(0),
            SIN_STRIDE=sin.stride(0),
            Q_EPS=q_eps,
            K_EPS=k_eps,
            ROPE_DTYPE=rope_dtype,
            BLOCK_H=block_heads,
            BLOCK_D=triton.next_power_of_2(dim),
            **output_args,
        )


def apply_vae_qk_norm_rope_(query, key, rotary_emb, eps):
    """Normalize and rotate the VAE's unweighted FP16 Q/K heads in place."""
    q, k = (t.view(-1, *t.shape[-2:]) for t in (query, key))
    cos, sin = (t.view(-1, t.shape[-1]) for t in rotary_emb)
    _launch_norm_rope(q, k, None, None, cos, sin, eps, eps, tl.float16)


@_qk_norm_rope_out.register_fake
def _(q, k, qw, kw, cos, sin, q_out, k_out, q_eps, k_eps, bf16_rope):
    pass


def _head_layout_error(q_weight, k_weight, cos, sin, rows, head_dim):
    if q_weight.shape != (head_dim,) or k_weight.shape != q_weight.shape or not q_weight.is_contiguous() or not k_weight.is_contiguous():
        return "Norm weights must be contiguous [head_dim] tensors"
    if cos.ndim != 2 or cos.shape != sin.shape or cos.shape[0] != rows or cos.stride(1) != 1 or sin.stride(1) != 1:
        return "Expected cos/sin [tokens, rotary_dim] with contiguous channels"
    if not 0 < cos.shape[1] <= head_dim or cos.shape[1] % 2:
        return "Expected a positive even rotary_dim <= head_dim"


def split_prepared_qkv(q_input, k_input, v_input, q_weight, k_weight, cos, sin, q_eps, k_eps, *, inplace_bf16=False):
    """Return contiguous heads, reusing separate Q/K projections in BF16 in-place mode."""
    dim = q_weight.numel()
    heads = q_input.shape[1] // dim
    shape = (q_input.shape[0], heads, dim)
    # A packed projection needs contiguous outputs for Ulysses. Separate projections can be reused.
    q = q_input if inplace_bf16 and q_input.is_contiguous() else q_input.new_empty(shape)
    k = k_input if inplace_bf16 and k_input.is_contiguous() else k_input.new_empty(shape)
    _qk_norm_rope_out(q_input.view(shape), k_input.view(shape), q_weight, k_weight, cos, sin, q, k, q_eps, k_eps, inplace_bf16)
    return q.view(shape), k.view(shape), v_input.contiguous().view(shape)


def prepare_qkv_norm_rope(q, k, v, norm_q, norm_k, rope, freqs, *, allow_bf16_rope=False):
    """Build the tensor and epsilon arguments shared by the Triton and XPU kernels."""
    if rope.layout != "split_half":
        return None
    if rope.compute_dtype != torch.float32 and not (allow_bf16_rope and rope.compute_dtype == q.dtype == torch.bfloat16):
        return None
    if not isinstance(freqs, tuple) or len(freqs) != 2:
        return None
    for norm in (norm_q, norm_k):
        if getattr(norm, "weight", None) is None or norm.sensitive_layer_dtype != norm.infer_dtype:
            return None
    # Adapter-aware RMSNorms resolve their delta here. Platform RMSNorms can store the final weight directly.
    qw, kw = (norm._get_actual_weight() if hasattr(norm, "_get_actual_weight") else norm.weight for norm in (norm_q, norm_k))
    cos, sin = freqs
    dim = qw.numel()
    if not dim or q.ndim != 2 or not q.shape[1] or q.shape[1] % dim or any(t.shape != q.shape or t.stride(1) != 1 for t in (q, k, v)):
        return None
    if q.dtype not in _SUPPORTED_DTYPES or any(t.dtype != q.dtype for t in (k, v, qw, kw)):
        return None
    if any(t.device != q.device for t in (k, v, qw, kw, cos, sin)):
        return None
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        return None
    if not all(math.isfinite(eps) and eps > 0 for eps in (norm_q.eps, norm_k.eps)):
        return None
    if _head_layout_error(qw, kw, cos, sin, q.shape[0], dim):
        return None
    return q, k, v, qw, kw, cos, sin, norm_q.eps, norm_k.eps


def pack_ulysses_qkv(weights, freqs, q, k, v, ipc):
    """Fuse H3 Q/K normalization and RoPE into the shared IPC layout."""
    if any(t.stride(-2) != ipc.dim or t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError("Fused MiniMax-H3 Q/K normalization requires contiguous heads and channels")
    cos, sin = freqs
    qw, kw = weights.norm_q._get_actual_weight(), weights.norm_k._get_actual_weight()
    if error := _head_layout_error(qw, kw, cos, sin, q.shape[0], ipc.dim):
        raise ValueError(error)
    packed = ipc.staging_buffer(q)
    _launch_norm_rope(
        q,
        k,
        qw,
        kw,
        cos,
        sin,
        weights.norm_q.eps,
        weights.norm_k.eps,
        rope_dtype=tl.bfloat16,
        v=v,
        staging=packed,
        peer_ptrs=ipc.memory.buffer_ptrs_dev,
        rank=ipc.rank,
        rows=q.shape[0],
        V_STRIDE=v.stride(0),
        GROUPS=ipc.groups,
        GROUP_HEADS=ipc.group_heads,
    )
    return packed


@QKV_NORM_ROPE_REGISTER("triton")
class TritonQKVNormRope:
    @staticmethod
    def apply(q, k, v, norm_q, norm_k, rope, freqs):
        if triton is None:
            return None
        args = prepare_qkv_norm_rope(q, k, v, norm_q, norm_k, rope, freqs, allow_bf16_rope=q.device.type in ("cuda", "xpu"))
        if args is None:
            return None
        return split_prepared_qkv(*args, inplace_bf16=rope.compute_dtype == torch.bfloat16)
