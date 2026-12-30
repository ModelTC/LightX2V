"""Opt-in CK FP8 attention for long BF16 self-attention sequences on RDNA4."""

from functools import cache

import torch
from loguru import logger

from lightx2v_platform.base.amd_rocm import is_rdna4
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

from .flash_attn import AiterAttnWeight

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


# On gfx1201 (56 heads x 128), quantization still costs more than it saves at
# 2048 tokens, but wins at 4096. Keep the short text refiner on the native path.
_MIN_FP8_TOKENS = 4096
_FP8_MAX = 448.0  # torch.float8_e4m3fn
# CK multiplies the Q/K descales into the softmax scale. Keep even their
# product divided by sqrt(128) normal in FP32: zero times a masked -inf is NaN.
_MIN_DESCALE = 2.0**-60


if triton is not None:

    @triton.jit
    def _quantize_bhsd_kernel(X, OUT, DESCALE, MEAN, S, stride_s, stride_h, D: tl.constexpr, LIMIT: tl.constexpr, BLOCK_S: tl.constexpr):
        rows = (tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        cols = tl.arange(0, D)
        mask = rows[:, None] < S
        # A view split from a fused QKV projection advances by 3 * H * D per token.
        offsets = rows[:, None] * stride_s + head * stride_h + cols[None, :]
        x = tl.load(X + offsets, mask, 0.0).to(tl.float32)
        if MEAN is not None:
            x -= tl.load(MEAN + head * D + cols)[None, :]
        y = tl.clamp(x * (1.0 / tl.load(DESCALE)), -LIMIT, LIMIT)
        tl.store(OUT + (head * S + rows[:, None]) * D + cols[None, :], y.to(OUT.dtype.element_ty), mask)


def _quantize_bhsd(x, mean=None):
    """Return [S,H,D] with strides (D,S*D,1) and a single FP32 dequantization scale."""
    s, h, d = x.shape
    # The infinity norm reduces max(abs(x)) without aminmax's full BF16 copy of strided views on ROCm.
    amax = torch.linalg.vector_norm(x, ord=float("inf")).float()
    if mean is not None:
        # Bound |K - mean| without materializing another full-sized K.
        amax = amax + mean.abs().amax()
    descale = (amax / _FP8_MAX).clamp_min(_MIN_DESCALE).reshape(1)
    out = torch.empty((h, s, d), dtype=torch.float8_e4m3fn, device=x.device)
    block_s = 64
    _quantize_bhsd_kernel[(triton.cdiv(s, block_s), h)](x, out, descale, mean, s, x.stride(0), x.stride(1), d, _FP8_MAX, block_s, num_warps=4)
    return out.transpose(0, 1), descale


@cache
def _fp8_varlen(use_ck):
    """AITER's CK per-tensor FP8 entry point, or None after a single warning."""
    if triton is None or not use_ck:
        logger.warning("aiter_attn_fp8 requires Triton and CK; falling back to aiter_attn")
        return None
    try:
        from aiter import flash_attn_varlen_fp8_pertensor_func
    except ImportError:
        logger.warning("This AITER has no per-tensor FP8 attention; falling back to aiter_attn")
        return None
    return flash_attn_varlen_fp8_pertensor_func


@cache
def _log_dispatch(reason=None):
    """Log the first real FP8 call and each unexpected fallback reason once across all blocks."""
    if reason is None:
        logger.info("aiter_attn_fp8: using CK per-tensor FP8 attention with centered keys and head-major layout")
    else:
        logger.warning("aiter_attn_fp8: {}; falling back to aiter_attn", reason)


def _supported(q, k, v, cu_q, cu_k, max_q, max_k):
    # Short sequences (in particular the text refiner) intentionally use native attention.
    if q.ndim == 3 and q.shape[0] < _MIN_FP8_TOKENS:
        return False
    if not q.is_cuda or not is_rdna4(q.device):
        reason = "requires gfx1200 or gfx1201"
    elif q.ndim != 3 or not q.shape[1] or q.shape[2] != 128:
        reason = "expected [tokens, heads, 128] inputs"
    elif any(t.shape != q.shape or t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v)):
        reason = "Q/K/V must have the same shape, BF16 dtype and device"
    elif any(t.stride(-1) != 1 for t in (q, k, v)):
        reason = "Q/K/V must have unit stride in the last dimension"
    elif max_q != q.shape[0] or max_k != q.shape[0]:
        reason = "expected a single full-length self-attention sequence"
    elif any(cu is None or cu.shape != (2,) or cu.dtype != torch.int32 or not cu.is_contiguous() or (not cu.is_cpu and cu.device != q.device) for cu in (cu_q, cu_k)):
        reason = "expected contiguous int32 cu_seqlens for one sequence"
    else:
        # Three E4M3 inputs plus the BF16 output. Under pressure the native path
        # can run directly on the original tensors without any layout copies.
        free = torch.cuda.mem_get_info(q.device)[0] + torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device)
        if free >= q.numel() * (3 + q.element_size()):
            return True
        reason = "insufficient device memory for FP8 inputs and BF16 output"
    _log_dispatch(reason)
    return False


@PLATFORM_ATTN_WEIGHT_REGISTER("aiter_attn_fp8")
class AiterFp8AttnWeight(AiterAttnWeight):
    """Lossy, non-causal attention. H3 can keep selected zero-based DiT blocks in BF16 via aiter_attn_fp8_setting.bf16_blocks."""

    def __init__(self, *, bf16_blocks=(), num_layers=None):
        if not isinstance(bf16_blocks, (list, tuple)) or any(type(i) is not int or i < 0 for i in bf16_blocks):
            raise ValueError("bf16_blocks must be a list of nonnegative block indices")
        if num_layers is not None and any(i >= num_layers for i in bf16_blocks):
            raise ValueError(f"bf16_blocks must contain zero-based indices below num_layers={num_layers}, got {bf16_blocks}")
        super().__init__()
        self.bf16_blocks = frozenset(bf16_blocks)
        self.flash_attn_varlen_fp8_func = _fp8_varlen(self.use_ck)

    @torch.compiler.disable
    def apply(self, q, k, v, cu_seqlens_q=None, cu_seqlens_kv=None, max_seqlen_q=None, max_seqlen_kv=None, **kwargs):
        """Keep the per-call eligibility and memory checks out of the compiled graph."""
        if kwargs.get("causal") or kwargs.get("is_causal") or kwargs.get("attn_mask") is not None or kwargs.get("attention_mask") is not None:
            raise ValueError("aiter_attn_fp8 only supports non-causal attention without a mask")

        attention = self.flash_attn_varlen_fp8_func
        # Use the runtime index, not the index of the reused block-offload buffer.
        if attention is None or kwargs.get("block_idx") in self.bf16_blocks or not _supported(q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv):
            return super().apply(q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv, **kwargs)

        with torch.cuda.device(q.device):
            # Subtracting one key vector per head shifts each QK row by
            # a constant before softmax and reduces FP8 rounding error.
            key_mean = k.sum(dim=0, dtype=torch.float32) / k.shape[0]
            q8, dq = _quantize_bhsd(q)
            k8, dk = _quantize_bhsd(k, key_mean)
            v8, dv = _quantize_bhsd(v)
            cu_q = cu_seqlens_q.to(q.device, non_blocking=True)
            cu_k = cu_seqlens_kv.to(q.device, non_blocking=True)
            out = attention(q8, k8, v8, dq, dk, dv, cu_q, cu_k, max_seqlen_q, max_seqlen_kv)
            _log_dispatch()
            return out.reshape(q.shape[0], -1)
