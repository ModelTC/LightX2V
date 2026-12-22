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

    @triton.jit
    def _qk_norm_rope_kernel(
        q,
        k,
        qw,
        kw,
        cos,
        sin,
        q_out,
        k_out,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        ROTARY: tl.constexpr,
        Q_STRIDE: tl.constexpr,
        K_STRIDE: tl.constexpr,
        COS_STRIDE: tl.constexpr,
        SIN_STRIDE: tl.constexpr,
        Q_EPS: tl.constexpr,
        K_EPS: tl.constexpr,
        BF16_ROPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        groups = tl.cdiv(HEADS, BLOCK_H)
        token = (pid // groups).to(tl.int64)
        head = (pid % groups) * BLOCK_H + tl.arange(0, BLOCK_H)
        d = tl.arange(0, BLOCK_D)
        offset = head[:, None] * DIM + d[None, :]
        mask = (head[:, None] < HEADS) & (d[None, :] < DIM)
        if tl.program_id(1) == 0:
            src, dst = q + token * Q_STRIDE, q_out + token * HEADS * DIM
            weight = tl.load(qw + d, d < DIM, 0).to(tl.float32)
            eps = Q_EPS
        else:
            src, dst = k + token * K_STRIDE, k_out + token * HEADS * DIM
            weight = tl.load(kw + d, d < DIM, 0).to(tl.float32)
            eps = K_EPS
        x = tl.load(src + offset, mask, 0)
        xf = x.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(xf * xf, 1) / DIM + eps)
        y = (xf * inv_rms[:, None] * weight[None, :]).to(x.dtype)
        partner = tl.where(d < ROTARY, (d + ROTARY // 2) % ROTARY, d)
        paired = tl.gather(y, tl.broadcast_to(partner[None, :], (BLOCK_H, BLOCK_D)), 1)
        # Round the two rotary products separately, as in the SGLang BF16 kernel.
        rotary_dtype: tl.constexpr = tl.bfloat16 if BF16_ROPE else tl.float32
        c = tl.load(cos + token * COS_STRIDE + d, d < ROTARY, 0).to(rotary_dtype).to(tl.float32)
        s = tl.load(sin + token * SIN_STRIDE + d, d < ROTARY, 0).to(rotary_dtype).to(tl.float32)
        a = (y.to(tl.float32) * c[None, :]).to(rotary_dtype).to(tl.float32)
        b = (paired.to(tl.float32) * s[None, :]).to(rotary_dtype).to(tl.float32)
        rotated = tl.where(d[None, :] < ROTARY // 2, a - b, a + b)
        tl.store(dst + offset, tl.where(d[None, :] < ROTARY, rotated, y), mask)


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
    if not q.shape[0]:
        return
    dim = qw.numel()
    heads = q.shape[1] // dim
    block_heads = 16
    with torch.get_device_module(q.device).device(q.device):
        _qk_norm_rope_kernel[(q.shape[0] * triton.cdiv(heads, block_heads), 2)](
            q,
            k,
            qw,
            kw,
            cos,
            sin,
            q_out,
            k_out,
            heads,
            dim,
            cos.shape[1],
            q.stride(0),
            k.stride(0),
            cos.stride(0),
            sin.stride(0),
            q_eps,
            k_eps,
            bf16_rope,
            block_heads,
            triton.next_power_of_2(dim),
            enable_fp_fusion=False,
        )


@_qk_norm_rope_out.register_fake
def _(q, k, qw, kw, cos, sin, q_out, k_out, q_eps, k_eps, bf16_rope):
    pass


def split_qkv_norm_rope(
    q_input: torch.Tensor,
    k_input: torch.Tensor,
    v_input: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_eps: float,
    k_eps: float,
    *,
    inplace_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return contiguous Q/K/V heads. In BF16 in-place mode the caller owns the projections."""
    if triton is None:
        raise RuntimeError("Fused QKV norm + RoPE requires Triton")
    dim = q_weight.numel()
    inputs = (q_input, k_input, v_input)
    if dim == 0 or any(t.ndim != 2 or t.shape != q_input.shape or t.shape[1] == 0 or t.shape[1] % dim or t.stride(1) != 1 for t in inputs):
        raise ValueError("Expected Q/K/V [tokens, heads * head_dim] tensors with contiguous channels")
    if q_weight.ndim != 1 or k_weight.shape != q_weight.shape or not q_weight.is_contiguous() or not k_weight.is_contiguous():
        raise ValueError("Norm weights must be contiguous [head_dim] tensors")
    if q_input.dtype not in _SUPPORTED_DTYPES or any(t.dtype != q_input.dtype for t in (*inputs[1:], q_weight, k_weight)):
        raise ValueError("QKV and norm weights must have matching FP16/BF16/FP32 dtypes")
    if any(t.device != q_input.device for t in (*inputs[1:], q_weight, k_weight, cos, sin)):
        raise ValueError("All inputs must be on the same device")
    if cos.ndim != 2 or sin.shape != cos.shape or cos.shape[0] != q_input.shape[0] or not 0 < cos.shape[1] <= dim or cos.shape[1] % 2:
        raise ValueError("Cos/sin must have shape [tokens, rotary_dim], with positive even rotary_dim <= head_dim")
    if cos.stride(1) != 1 or sin.stride(1) != 1 or cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise ValueError("Cos/sin must be FP32 with contiguous channels")
    if not all(math.isfinite(eps) and eps > 0 for eps in (q_eps, k_eps)):
        raise ValueError("Norm eps must be positive and finite")
    heads = q_input.shape[1] // dim
    shape = (q_input.shape[0], heads, dim)
    # A packed projection needs contiguous outputs for Ulysses. Separate projections can be reused.
    q = q_input if inplace_bf16 and q_input.is_contiguous() else q_input.new_empty(shape)
    k = k_input if inplace_bf16 and k_input.is_contiguous() else k_input.new_empty(shape)
    _qk_norm_rope_out(q_input, k_input, q_weight, k_weight, cos, sin, q, k, q_eps, k_eps, inplace_bf16)
    v = v_input.contiguous() if inplace_bf16 else v_input.clone(memory_format=torch.contiguous_format)
    return q.view(shape), k.view(shape), v.view(shape)


def prepare_qkv_norm_rope(q, k, v, norm_q, norm_k, rope, freqs, *, allow_bf16_rope=False):
    """Build the tensor and epsilon arguments shared by the Triton and XPU kernels."""
    if rope.layout != "split_half":
        return None
    if rope.compute_dtype != torch.float32 and not (allow_bf16_rope and rope.compute_dtype == q.dtype == torch.bfloat16):
        return None
    if q.dtype not in _SUPPORTED_DTYPES or any(t.device != q.device or t.dtype != q.dtype for t in (k, v)):
        return None
    if not isinstance(freqs, tuple) or len(freqs) != 2:
        return None
    cos, sin = freqs
    if cos.ndim != 2 or sin.shape != cos.shape or cos.shape[0] != q.shape[0] or any(t.device != q.device or t.dtype != torch.float32 or t.stride(1) != 1 for t in freqs):
        return None

    for norm in (norm_q, norm_k):
        weight = getattr(norm, "weight", None)
        if weight is None or weight.device != q.device or weight.dtype != q.dtype or not weight.is_contiguous() or norm.sensitive_layer_dtype != norm.infer_dtype:
            return None
    # Adapter-aware RMSNorms resolve their delta here. Platform RMSNorms can store the final weight directly.
    qw, kw = (norm._get_actual_weight() if hasattr(norm, "_get_actual_weight") else norm.weight for norm in (norm_q, norm_k))
    return q, k, v, qw, kw, cos, sin, norm_q.eps, norm_k.eps


@QKV_NORM_ROPE_REGISTER("triton")
class TritonQKVNormRope:
    @staticmethod
    def apply(q, k, v, norm_q, norm_k, rope, freqs):
        if triton is None:
            return None
        args = prepare_qkv_norm_rope(q, k, v, norm_q, norm_k, rope, freqs, allow_bf16_rope=q.device.type in ("cuda", "xpu"))
        if args is None:
            return None
        return split_qkv_norm_rope(*args, inplace_bf16=rope.compute_dtype == torch.bfloat16)


def try_split_qkv_norm_rope(q, k, v, norm_q, norm_k, rope, freqs, backend="triton"):
    """Apply a registered fused backend, returning None when it cannot run."""
    backend_cls = QKV_NORM_ROPE_REGISTER.get(backend)
    if backend_cls is None:
        return None
    return backend_cls().apply(q, k, v, norm_q, norm_k, rope, freqs)
