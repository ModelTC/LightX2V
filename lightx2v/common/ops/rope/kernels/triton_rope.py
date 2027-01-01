"""Fused Triton real-valued RoPE kernel with pass-through dimensions.

``TorchRealRope`` currently materializes several full-size FP32 temporaries
(rotation, multiplications, concatenations of the rotated halves and of the
unrotated pass-through channels). The kernel here performs the rotation and
writes the final layout in one pass over ``x``:

* supports both ``split_half`` and ``interleaved`` layouts,
* supports full-width (``[..., rotary_dim]``) and half-width
  (``[..., rotary_dim // 2]``) cosine/sine caches,
* supports per-head or head-broadcast frequency caches,
* forwards trailing ``head_dim - rotary_dim`` channels unchanged.

Device support is limited to backends with a Triton runtime (XPU/CUDA);
everything else keeps the existing PyTorch path.
"""

from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - Triton is optional in some setups
    triton = None
    tl = None
    HAS_TRITON = False


@dataclass(frozen=True)
class RopeLaunchConfig:
    block_m: int
    num_warps: int


def triton_rope_launch_config(device, *, head_dim, rows):
    """Rows per program / warp count for the fused RoPE kernel.

    The kernel is memory bound: small blocks keep all SMs busy, while 4 warps
    is enough to saturate the vector pipes for the head sizes used by video
    and image transformers (64-128).
    """
    block_m = 8 if rows >= 4096 else 4
    num_warps = 8 if head_dim > 128 else 4
    return RopeLaunchConfig(block_m, num_warps)


def _supported_device(device):
    return device.type in ("xpu", "cuda")


if HAS_TRITON:

    @triton.jit
    def _real_rope_fwd_kernel(
        X,
        COS,
        SIN,
        OUT,
        M,
        H,
        D: tl.constexpr,
        R: tl.constexpr,
        F: tl.constexpr,
        SPLIT_HALF: tl.constexpr,
        PER_HEAD_FREQ: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        d = tl.arange(0, BLOCK_D)

        row_mask = rows < M
        col_mask = d < D
        offs = rows[:, None] * D + d[None, :]
        mask = row_mask[:, None] & col_mask[None, :]

        half: tl.constexpr = R // 2
        if SPLIT_HALF:
            is_first = d < half
            partner_d = tl.where(is_first, d + half, d - half)
        else:
            is_first = (d % 2) == 0
            partner_d = d ^ 1
        partner_d = tl.where(d < R, partner_d, d)
        partner = tl.load(
            X + rows[:, None] * D + partner_d[None, :],
            mask=row_mask[:, None] & (d[None, :] < R),
            other=0.0,
        )

        if PER_HEAD_FREQ:
            frow = rows
        else:
            frow = rows // H
        if F == R:
            fidx = d
        elif SPLIT_HALF:
            fidx = d % half
        else:
            fidx = d // 2
        freq_offs = frow[:, None] * F + fidx[None, :]
        freq_mask = row_mask[:, None] & (d[None, :] < R)
        cos = tl.load(COS + freq_offs, mask=freq_mask, other=1.0).to(tl.float32)
        sin = tl.load(SIN + freq_offs, mask=freq_mask, other=0.0).to(tl.float32)

        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        sign = tl.where(is_first, -1.0, 1.0)[None, :]
        rotated = x * cos + sign * partner.to(tl.float32) * sin
        out = tl.where(d[None, :] < R, rotated, x)
        tl.store(OUT + offs, out.to(OUT.type.element_ty), mask=mask)


def _normalize_freqs(cos, sin, shape, rotary_dim):
    """Validate broadcast contract; return (cos, sin, per_head) or None."""
    if cos.shape != sin.shape:
        return None
    width = cos.shape[-1]
    if width not in (rotary_dim, rotary_dim // 2):
        return None
    if cos.numel() != sin.numel():
        return None
    lead = shape[:-2]
    if cos.shape == shape[:-1] + (width,):
        return cos, sin, True
    if cos.shape == lead + (width,) or cos.shape == lead + (1, width):
        return cos, sin, False
    return None


def apply_real_rope_triton(
    x: torch.Tensor,
    cos,
    sin,
    rotary_dim: int,
    layout: str,
    compute_dtype: torch.dtype = torch.float32,
):
    """Fused RoPE on ``x`` (..., H, D); returns ``None`` when unsupported."""
    if not HAS_TRITON or compute_dtype != torch.float32:
        return None
    if not isinstance(x, torch.Tensor) or not isinstance(cos, torch.Tensor):
        return None
    if not isinstance(sin, torch.Tensor) or not _supported_device(x.device):
        return None
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if cos.device != x.device or sin.device != x.device:
        return None
    if cos.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if sin.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if layout not in ("split_half", "interleaved"):
        return None
    if x.ndim < 2 or not x.is_contiguous():
        return None
    head_dim = x.shape[-1]
    if rotary_dim <= 0 or rotary_dim % 2 or rotary_dim > head_dim:
        return None
    if not cos.is_contiguous() or not sin.is_contiguous():
        # Frequency caches are small relative to activations; materializing
        # them once per call still beats the generic multi-pass path.
        try:
            cos = cos.contiguous()
            sin = sin.contiguous()
        except Exception:
            return None
    normalized = _normalize_freqs(cos, sin, x.shape, rotary_dim)
    if normalized is None:
        return None
    cos, sin, per_head = normalized

    heads = x.shape[-2]
    rows = x.numel() // head_dim
    launch = triton_rope_launch_config(x.device, head_dim=head_dim, rows=rows)
    out = torch.empty_like(x)
    grid = (triton.cdiv(rows, launch.block_m),)
    _real_rope_fwd_kernel[grid](
        x,
        cos,
        sin,
        out,
        rows,
        heads,
        D=head_dim,
        R=rotary_dim,
        F=cos.shape[-1],
        SPLIT_HALF=layout == "split_half",
        PER_HEAD_FREQ=per_head,
        BLOCK_M=launch.block_m,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=launch.num_warps,
    )
    return out
