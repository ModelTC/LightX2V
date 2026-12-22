from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from lightx2v_platform.ops.rope.rope_template import RopeTemplate
from lightx2v_platform.registry_factory import PLATFORM_ROPE_REGISTER


def _normalize_cos_sin_cache(cos_sin_cache, device):
    if isinstance(cos_sin_cache, (tuple, list)):
        if len(cos_sin_cache) != 2:
            raise ValueError(f"cos_sin_cache must contain (cos, sin), got {len(cos_sin_cache)} entries.")
        cos, sin = cos_sin_cache
        if not torch.is_tensor(cos) or not torch.is_tensor(sin):
            raise TypeError("cos_sin_cache tuple entries must be torch.Tensor instances.")
        if torch.is_complex(cos) or torch.is_complex(sin):
            raise TypeError("cos_sin_cache tuple entries must be real tensors.")
    elif torch.is_tensor(cos_sin_cache) and torch.is_complex(cos_sin_cache):
        cos, sin = cos_sin_cache.real, cos_sin_cache.imag
    else:
        raise TypeError("cos_sin_cache must be a complex tensor or a (cos, sin) tuple of real tensors.")

    def to_2d(cache, name):
        if cache.ndim == 3 and cache.shape[1] == 1:
            cache = cache.squeeze(1)
        elif cache.ndim != 2:
            raise ValueError(f"{name} cache must have shape [seq, dim/2] or [seq, 1, dim/2], got {tuple(cache.shape)}.")
        cache = cache.to(device=device).contiguous()
        if cache.shape[0] == 0 or cache.shape[1] == 0:
            raise ValueError(f"{name} cache must be non-empty, got shape={tuple(cache.shape)}.")
        return cache

    cos = to_2d(cos, "cos")
    sin = to_2d(sin, "sin")
    if cos.shape != sin.shape:
        raise ValueError(f"cos/sin cache shapes must match, got cos={tuple(cos.shape)}, sin={tuple(sin.shape)}.")
    return cos, sin


def _is_complex_cache(cos_sin_cache) -> bool:
    return torch.is_tensor(cos_sin_cache) and torch.is_complex(cos_sin_cache)


def _resolve_rotary_dim(rotary_dim, cos_width: int, head_dim: int, *, from_complex: bool) -> int:
    if rotary_dim is None:
        if from_complex or cos_width * 2 <= head_dim:
            rotary_dim = cos_width * 2
        else:
            rotary_dim = cos_width
    else:
        if isinstance(rotary_dim, torch.Tensor):
            if rotary_dim.numel() != 1:
                raise ValueError(f"rotary_dim must be a scalar, got shape={tuple(rotary_dim.shape)}.")
            rotary_dim = rotary_dim.item()
        if isinstance(rotary_dim, bool):
            raise TypeError("rotary_dim must be an integer, got bool.")
        if isinstance(rotary_dim, float):
            if not rotary_dim.is_integer():
                raise ValueError(f"rotary_dim must be an even integer, got {rotary_dim}.")
            rotary_dim = int(rotary_dim)
        elif not isinstance(rotary_dim, int):
            try:
                rotary_dim = int(rotary_dim)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"rotary_dim must be an integer, got {type(rotary_dim).__name__}.") from exc

    if rotary_dim <= 0 or rotary_dim % 2:
        raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}.")
    if rotary_dim > head_dim:
        raise ValueError(f"RoPE rotary_dim={rotary_dim} exceeds head_dim={head_dim}.")
    if from_complex:
        if cos_width * 2 != rotary_dim:
            raise ValueError(f"Complex cos/sin cache has width {cos_width}, which implies rotary_dim={cos_width * 2}, got rotary_dim={rotary_dim}.")
    elif cos_width not in (rotary_dim, rotary_dim // 2):
        raise ValueError(f"cos/sin cache width must be rotary_dim ({rotary_dim}) or rotary_dim // 2 ({rotary_dim // 2}), got {cos_width}.")
    return rotary_dim


def _prepare_cos_sin(cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int, *, layout: str, from_complex: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if from_complex:
        return cos.contiguous(), sin.contiguous()

    half = rotary_dim // 2
    if cos.shape[-1] == rotary_dim:
        if layout == "interleaved":
            cos, sin = cos[..., 0::2], sin[..., 0::2]
        else:
            cos, sin = cos[..., :half], sin[..., :half]
    return cos.contiguous(), sin.contiguous()


def _select_positions(cos: torch.Tensor, sin: torch.Tensor, seqlen: int, positions) -> tuple[torch.Tensor, torch.Tensor]:
    if positions is None:
        if cos.shape[0] < seqlen:
            raise ValueError(f"RoPE cache has {cos.shape[0]} positions, expected at least {seqlen}.")
        return cos, sin
    positions = torch.as_tensor(positions, device=cos.device, dtype=torch.long).reshape(-1)
    if positions.numel() != seqlen:
        raise ValueError(f"positions must contain {seqlen} entries, got {positions.numel()}.")
    return cos.index_select(0, positions).contiguous(), sin.index_select(0, positions).contiguous()


def _apply_rotary_tensor_torch(
    x_in: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool,
) -> torch.Tensor:
    seqlen = x_in.shape[1]
    rotary_dim = cos.shape[-1] * 2
    if cos.shape[0] < seqlen:
        raise ValueError(f"RoPE cache has {cos.shape[0]} positions, expected at least {seqlen}.")

    # Match the Triton kernel: rotate in FP32, then write back in the input dtype.
    cos = cos[:seqlen].to(device=x_in.device, dtype=torch.float32).unsqueeze(0).unsqueeze(2)
    sin = sin[:seqlen].to(device=x_in.device, dtype=torch.float32).unsqueeze(0).unsqueeze(2)
    x_rot = x_in[..., :rotary_dim].to(torch.float32)
    x_pass = x_in[..., rotary_dim:]

    if interleaved:
        first, second = x_rot[..., 0::2], x_rot[..., 1::2]
        first_out = first * cos - second * sin
        second_out = first * sin + second * cos
        output = torch.stack((first_out, second_out), dim=-1).flatten(-2)
    else:
        first, second = x_rot.chunk(2, dim=-1)
        first_out = first * cos - second * sin
        second_out = first * sin + second * cos
        output = torch.cat((first_out, second_out), dim=-1)

    output = output.to(dtype=x_in.dtype)
    if x_pass.shape[-1]:
        output = torch.cat((output, x_pass), dim=-1)
    return output


def _apply_rotary_tensor(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, interleaved: bool) -> torch.Tensor:
    original_ndim = x.ndim
    if original_ndim == 2:
        x_in = x.unsqueeze(0).unsqueeze(2)
    elif original_ndim == 3:
        x_in = x.unsqueeze(0)
    else:
        x_in = x

    if x_in.device.type != "cuda" or triton is None:
        output = _apply_rotary_tensor_torch(x_in, cos, sin, interleaved=interleaved)
    else:
        output = apply_rotary(x_in, cos, sin, interleaved=interleaved)
    if original_ndim == 2:
        output = output.squeeze(0).squeeze(1)
    elif original_ndim == 3:
        output = output.squeeze(0)
    return output.to(dtype=x.dtype)


@PLATFORM_ROPE_REGISTER("iluvatar_wan_rope")
class IluvatarWanRope(RopeTemplate):
    def __init__(self, layout="interleaved", compute_dtype=torch.float32):
        super().__init__(layout=layout, compute_dtype=compute_dtype)

    def _prepare_cos_sin_cache(self, head_dim: int, cos_sin_cache, rotary_dim, device) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = _normalize_cos_sin_cache(cos_sin_cache, device)
        from_complex = _is_complex_cache(cos_sin_cache)
        resolved_rotary_dim = _resolve_rotary_dim(rotary_dim, cos.shape[-1], head_dim, from_complex=from_complex)
        cos, sin = _prepare_cos_sin(cos, sin, resolved_rotary_dim, layout=self.layout, from_complex=from_complex)
        return cos, sin

    def apply_single(
        self,
        x: torch.Tensor,
        cos_sin_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        rotary_dim: int | None = None,
        **kwargs,
    ):
        if not torch.is_tensor(x):
            raise TypeError(f"IluvatarWanRope expects a torch.Tensor input, got {type(x).__name__}.")
        if x.ndim not in (2, 3, 4):
            raise ValueError(f"IluvatarWanRope expects 2D [seq, dim], 3D [seq, heads, dim], or 4D [batch, seq, heads, dim] tensors, got {tuple(x.shape)}.")
        cos, sin = self._prepare_cos_sin_cache(x.shape[-1], cos_sin_cache, rotary_dim, x.device)
        seqlen = x.shape[0] if x.ndim < 4 else x.shape[1]
        cos, sin = _select_positions(cos, sin, seqlen, kwargs.pop("positions", None))
        return _apply_rotary_tensor(x, cos, sin, interleaved=self.layout == "interleaved")

    def apply(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        cos_sin_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor | None = None,
        rotary_dim: int | None = None,
        **kwargs,
    ):
        """
        Apply WAN RoPE using triton operations, optimized for Iluvatar cuda.
        Args:
            xq: Query tensor
            xk: Key tensor
            cos_sin_cache: Complex or (cos, sin) RoPE cache
            positions: Optional token positions used to index the RoPE cache
            rotary_dim: Optional RoPE width (for example 96 for a partial 96/128 H3 RoPE)

        Returns:
            Tuple of (xq, xk) with rotary embedding applied
        """
        if xq.ndim not in (3, 4) or xk.ndim != xq.ndim:
            raise ValueError(f"IluvatarWanRope expects 3D [seq, heads, dim] or 4D [batch, seq, heads, dim] tensors, got q={tuple(xq.shape)}, k={tuple(xk.shape)}.")
        if xq.device != xk.device:
            raise ValueError(f"IluvatarWanRope requires Q/K on the same device, got q={xq.device}, k={xk.device}.")
        if xq.shape[-1] != xk.shape[-1]:
            raise ValueError(f"IluvatarWanRope requires matching head_dim for Q/K, got q={tuple(xq.shape)}, k={tuple(xk.shape)}.")
        if xq.ndim == 4 and xq.shape[0] != xk.shape[0]:
            raise ValueError(f"IluvatarWanRope requires matching Q/K batch sizes, got q={tuple(xq.shape)}, k={tuple(xk.shape)}.")

        seqlen_q = xq.shape[0] if xq.ndim == 3 else xq.shape[1]
        seqlen_k = xk.shape[0] if xk.ndim == 3 else xk.shape[1]
        if positions is not None and seqlen_q != seqlen_k:
            raise ValueError(f"positions requires matching Q/K sequence lengths, got q={seqlen_q}, k={seqlen_k}.")

        cos, sin = self._prepare_cos_sin_cache(xq.shape[-1], cos_sin_cache, rotary_dim, xq.device)
        if positions is not None:
            cos, sin = _select_positions(cos, sin, seqlen_q, positions)
        elif cos.shape[0] < max(seqlen_q, seqlen_k):
            raise ValueError(f"RoPE cache has {cos.shape[0]} positions, expected at least {max(seqlen_q, seqlen_k)}.")

        interleaved = self.layout == "interleaved"
        return _apply_rotary_tensor(xq, cos, sin, interleaved=interleaved), _apply_rotary_tensor(xk, cos, sin, interleaved=interleaved)


def _triton_jit(fn):
    return fn if triton is None else triton.jit(fn)


@_triton_jit
def rotary_kernel(
    OUT,  # Pointers to matrices
    X,
    COS,
    SIN,
    CU_SEQLENS,
    SEQLEN_OFFSETS,  # this could be int or a pointer
    # Matrix dimensions
    seqlen,
    nheads,
    seqlen_ro,
    # strides
    stride_out_batch,
    stride_out_seqlen,
    stride_out_nheads,
    stride_out_headdim,
    stride_x_batch,
    stride_x_seqlen,
    stride_x_nheads,
    stride_x_headdim,
    # Meta-parameters
    # We want ROTARY_DIM to be constexpr, otherwise the triton compiler doesn't know that
    # the mask is constant every 8 elements, and it will generate LDG.16 instead of LDG.128
    ROTARY_DIM: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_SEQLEN_OFFSETS_TENSOR: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    CONJUGATE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    ROTARY_DIM_HALF: tl.constexpr = ROTARY_DIM // 2
    BLOCK_K_HALF: tl.constexpr = BLOCK_K // 2
    pid_head = tl.program_id(axis=0)
    pid_m = tl.program_id(axis=1)
    pid_batch = tl.program_id(axis=2)

    if not IS_VARLEN:
        X = X + pid_batch * stride_x_batch
        OUT = OUT + pid_batch * stride_out_batch
    else:
        start_idx = tl.load(CU_SEQLENS + pid_batch)
        seqlen = tl.load(CU_SEQLENS + pid_batch + 1) - start_idx
        X = X + start_idx * stride_x_seqlen
        OUT = OUT + start_idx * stride_out_seqlen

    if pid_m * BLOCK_M >= seqlen:
        return

    rh = pid_head * BLOCK_H + tl.arange(0, BLOCK_H)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    if not IS_SEQLEN_OFFSETS_TENSOR:
        rm_cs = rm + SEQLEN_OFFSETS
    else:
        rm_cs = rm + tl.load(SEQLEN_OFFSETS + pid_batch)

    rk_half = tl.arange(0, BLOCK_K_HALF)
    COS = COS + (rm_cs[:, None] * ROTARY_DIM_HALF + rk_half[None, :])
    SIN = SIN + (rm_cs[:, None] * ROTARY_DIM_HALF + rk_half[None, :])
    mask_cs = (rm_cs[:, None] < seqlen_ro) & (rk_half[None, :] < ROTARY_DIM_HALF)
    cos = tl.load(COS, mask=mask_cs, other=1.0).to(tl.float32)
    sin = tl.load(SIN, mask=mask_cs, other=0.0).to(tl.float32)
    if CONJUGATE:
        sin = -sin

    if not INTERLEAVED:
        # Load the 1st and 2nd halves of X, do calculation, then store to 1st and 2nd halves of OUT
        X = X + (rh[:, None, None] * stride_x_nheads + rm[None, :, None] * stride_x_seqlen + rk_half[None, None, :] * stride_x_headdim)
        OUT = OUT + (rh[:, None, None] * stride_out_nheads + rm[None, :, None] * stride_out_seqlen + rk_half[None, None, :] * stride_out_headdim)
        mask = (rh[:, None, None] < nheads) & (rm[None, :, None] < seqlen) & (rk_half[None, None, :] < ROTARY_DIM_HALF)
        x0 = tl.load(X, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(
            X + ROTARY_DIM_HALF * stride_x_headdim,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        o0 = x0 * cos - x1 * sin
        o1 = x0 * sin + x1 * cos
        tl.store(OUT, o0, mask=mask)
        tl.store(OUT + ROTARY_DIM_HALF * stride_out_headdim, o1, mask=mask)
    else:
        rk = tl.arange(0, BLOCK_K)
        X = X + (rh[:, None, None] * stride_x_nheads + rm[None, :, None] * stride_x_seqlen + rk[None, None, :] * stride_x_headdim)
        OUT = OUT + (rh[:, None, None] * stride_out_nheads + rm[None, :, None] * stride_out_seqlen + rk[None, None, :] * stride_out_headdim)
        mask = (rh[:, None, None] < nheads) & (rm[None, :, None] < seqlen) & (rk[None, None, :] < ROTARY_DIM)
        x = tl.load(X, mask=mask, other=0.0).to(tl.float32)
        x0, x1 = tl.split(tl.reshape(x, [BLOCK_H, BLOCK_M, BLOCK_K_HALF, 2]))
        o0 = x0 * cos - x1 * sin
        o1 = x0 * sin + x1 * cos
        o = tl.reshape(tl.join(o0, o1), [BLOCK_H, BLOCK_M, BLOCK_K])
        tl.store(OUT, o, mask=mask)


def apply_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seqlen_offsets: int | torch.Tensor = 0,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
    interleaved=False,
    inplace=False,
    conjugate=False,
) -> torch.Tensor:
    """
    Arguments:
        x: (batch, seqlen, nheads, headdim) if cu_seqlens is None
            else (total_seqlen, nheads, headdim).
        cos: (seqlen_ro, rotary_dim / 2)
        sin: (seqlen_ro, rotary_dim / 2)
        seqlen_offsets: integer or integer tensor of size (batch,)
        cu_seqlens: (batch + 1,) or None
        max_seqlen: int
    Returns:
        y: (batch, seqlen, nheads, headdim)
    """
    if triton is None:
        raise RuntimeError("Triton is required for the CUDA RoPE kernel.")

    is_varlen = cu_seqlens is not None
    if not is_varlen:
        batch, seqlen, nheads, headdim = x.shape
    else:
        assert max_seqlen is not None, "If cu_seqlens is passed in, then max_seqlen must be passed"
        _, nheads, headdim = x.shape
        batch_p_1 = cu_seqlens.shape[0]
        batch = batch_p_1 - 1
        seqlen = max_seqlen
    seqlen_ro, rotary_dim = cos.shape
    assert sin.shape == cos.shape
    rotary_dim *= 2
    assert rotary_dim <= headdim, "rotary_dim must be <= headdim"
    assert headdim <= 256, "Only support headdim <= 256"
    assert seqlen_ro >= seqlen, "seqlen_ro must be >= seqlen"

    cos, sin = cos.contiguous(), sin.contiguous()
    if isinstance(seqlen_offsets, torch.Tensor):
        assert seqlen_offsets.shape == (batch,)
        assert seqlen_offsets.dtype in [torch.int32, torch.int64]
        seqlen_offsets = seqlen_offsets.contiguous()
    else:
        assert seqlen_offsets + seqlen <= seqlen_ro

    output = torch.empty_like(x) if not inplace else x
    if rotary_dim < headdim and not inplace:
        output[..., rotary_dim:].copy_(x[..., rotary_dim:])

    def grid(META):
        return (triton.cdiv(nheads, META["BLOCK_H"]), triton.cdiv(seqlen, META["BLOCK_M"]), batch)

    BLOCK_M = 8 if rotary_dim <= 128 else 4
    BLOCK_K = triton.next_power_of_2(rotary_dim)

    # Need this, otherwise Triton tries to launch from cuda:0 and we get
    # ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)

    rotary_kernel[grid](
        output,  # data ptrs
        x,
        cos,
        sin,
        cu_seqlens,
        seqlen_offsets,
        seqlen,  # shapes
        nheads,
        seqlen_ro,
        output.stride(0) if not is_varlen else 0,  # batch_strides if not varlen else 0
        output.stride(-3),  # seqlen_stride or total_seqlen_stride
        output.stride(-2),  # nheads_stride
        output.stride(-1),  # headdim_stride
        x.stride(0) if not is_varlen else 0,  # batch_strides if not varlen else 0
        x.stride(-3),  # seqlen stride or total_seqlen_stride
        x.stride(-2),  # nheads stride
        x.stride(-1),  # headdim stride
        ROTARY_DIM=rotary_dim,
        BLOCK_K=BLOCK_K,
        IS_SEQLEN_OFFSETS_TENSOR=isinstance(seqlen_offsets, torch.Tensor),
        IS_VARLEN=is_varlen,
        INTERLEAVED=interleaved,
        CONJUGATE=conjugate,
        BLOCK_M=BLOCK_M,
        BLOCK_H=2,
    )
    return output
