"""Bitwise-exact fused Triton Snake and SnakeBeta activation kernels.

Replaces the 7-to-9-kernel eager sequence::

    alpha = torch.exp(alpha) if logscale else alpha
    beta = torch.exp(beta) if logscale else beta
    flat + (beta + eps).reciprocal() * torch.sin(alpha * flat).pow(2)

with a single Triton pass over global memory while replaying the exact fp32
opmath rounding chain of eager PyTorch across fp32, bf16, and fp16.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    libdevice = None
    HAS_TRITON = False

SNAKE_BLOCK_SIZE = 2048
MAX_SNAKE_LENGTH = 65535 * SNAKE_BLOCK_SIZE
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_IS_HIP_BACKEND = torch.version.hip is not None
_TRITON_LAUNCH_KWARGS: dict[str, object] = {"enable_fp_fusion": False} if _IS_HIP_BACKEND else {"enable_fp_fusion": False, "enable_reflect_ftz": False}


def _valid_param_shape(param: Tensor, channels: int) -> bool:
    return param.shape in ((channels,), (channels, 1), (1, channels, 1))


def snake_eager(
    x: Tensor,
    alpha: Tensor,
    beta: Tensor | None = None,
    *,
    logscale: bool = False,
    eps: float = 1e-9,
) -> Tensor:
    shape = x.shape
    flat = x.reshape(shape[0], shape[1], -1)
    alpha_view = alpha.reshape(1, -1, 1)
    if logscale:
        alpha_view = torch.exp(alpha_view)
    if beta is None:
        beta_view = alpha_view
    else:
        beta_view = beta.reshape(1, -1, 1)
        if logscale:
            beta_view = torch.exp(beta_view)
    out = flat + (beta_view + eps).reciprocal() * torch.sin(alpha_view * flat).pow(2)
    return out.reshape(shape)


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "channels",
            "length",
            "stride_b",
            "stride_c",
            "stride_out_b",
            "stride_out_c",
            "eps",
        ]
    )
    def _snake1d_forward_kernel(
        x_ptr,
        alpha_ptr,
        beta_ptr,
        out_ptr,
        channels,
        stride_b,
        stride_c,
        stride_out_b,
        stride_out_c,
        length,
        eps,
        BLOCK: tl.constexpr,
        HAS_BETA: tl.constexpr,
        LOGSCALE: tl.constexpr,
        USE_TRITON_DIV_RN: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        batch = row // channels
        channel = row % channels
        pos = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = pos < length
        x_off = batch * stride_b + channel * stride_c + pos
        out_off = batch * stride_out_b + channel * stride_out_c + pos

        x = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        dtype = x.dtype
        xf = x.to(tl.float32)

        alpha = tl.load(alpha_ptr + channel).to(tl.float32)
        if LOGSCALE:
            alpha = libdevice.exp(alpha).to(dtype).to(tl.float32)

        if HAS_BETA:
            beta = tl.load(beta_ptr + channel).to(tl.float32)
            if LOGSCALE:
                beta = libdevice.exp(beta).to(dtype).to(tl.float32)
        else:
            beta = alpha

        denom = (beta + eps).to(dtype).to(tl.float32)
        if USE_TRITON_DIV_RN:
            inv_beta = tl.div_rn(1.0, denom).to(dtype).to(tl.float32)
        else:
            inv_beta = libdevice.div_rn(1.0, denom).to(dtype).to(tl.float32)

        scaled = (alpha * xf).to(dtype).to(tl.float32)
        sine = libdevice.sin(scaled).to(dtype).to(tl.float32)
        square = (sine * sine).to(dtype).to(tl.float32)
        term = (inv_beta * square).to(dtype).to(tl.float32)
        out = (xf + term).to(dtype)
        tl.store(out_ptr + out_off, out, mask=mask)

    def _launch_snake_kernel(
        x: Tensor,
        alpha: Tensor,
        beta: Tensor | None,
        logscale: bool,
        eps: float,
    ) -> Tensor:
        shape = x.shape
        flat = x.reshape(shape[0], shape[1], -1)
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        alpha_1d = alpha.reshape(-1)
        if alpha_1d.stride(0) != 1:
            alpha_1d = alpha_1d.contiguous()
        has_beta = beta is not None
        if has_beta:
            beta_1d = beta.reshape(-1)
            if beta_1d.stride(0) != 1:
                beta_1d = beta_1d.contiguous()
        else:
            beta_1d = alpha_1d

        batch_size, channels, length = flat.shape
        out = torch.empty_like(flat)
        if flat.numel() > 0:
            block = min(triton.next_power_of_2(length), SNAKE_BLOCK_SIZE)
            grid = (batch_size * channels, triton.cdiv(length, block))
            device_index = flat.device.index
            if device_index is not None and device_index != torch.cuda.current_device():
                with torch.cuda.device(flat.device):
                    _snake1d_forward_kernel[grid](
                        flat,
                        alpha_1d,
                        beta_1d,
                        out,
                        channels,
                        flat.stride(0),
                        flat.stride(1),
                        out.stride(0),
                        out.stride(1),
                        length,
                        float(eps),
                        BLOCK=block,
                        HAS_BETA=has_beta,
                        LOGSCALE=logscale,
                        USE_TRITON_DIV_RN=_IS_HIP_BACKEND,
                        **_TRITON_LAUNCH_KWARGS,
                    )
            else:
                _snake1d_forward_kernel[grid](
                    flat,
                    alpha_1d,
                    beta_1d,
                    out,
                    channels,
                    flat.stride(0),
                    flat.stride(1),
                    out.stride(0),
                    out.stride(1),
                    length,
                    float(eps),
                    BLOCK=block,
                    HAS_BETA=has_beta,
                    LOGSCALE=logscale,
                    USE_TRITON_DIV_RN=_IS_HIP_BACKEND,
                    **_TRITON_LAUNCH_KWARGS,
                )
        return out.reshape(shape)

    @torch.library.custom_op("lightx2v::snake", mutates_args=(), device_types="cuda")
    def _snake_cuda_op(
        x: Tensor,
        alpha: Tensor,
        beta: Tensor | None,
        logscale: bool,
        eps: float,
    ) -> Tensor:
        return _launch_snake_kernel(x, alpha, beta, logscale, eps)

    @_snake_cuda_op.register_fake
    def _snake_cuda_fake(
        x: Tensor,
        alpha: Tensor,
        beta: Tensor | None,
        logscale: bool,
        eps: float,
    ) -> Tensor:
        del alpha, beta, logscale, eps
        return torch.empty_like(x)

else:
    _launch_snake_kernel = None
    _snake_cuda_op = None


def can_use_triton_snake(
    x: Tensor,
    alpha: Tensor,
    beta: Tensor | None = None,
) -> bool:
    """Return True when the fused Triton Snake kernel can execute this call."""
    if not HAS_TRITON or _snake_cuda_op is None:
        return False
    if not x.is_cuda or alpha.device != x.device:
        return False
    if x.dtype != alpha.dtype or x.dtype not in SUPPORTED_DTYPES:
        return False
    if x.ndim < 2 or not _valid_param_shape(alpha, x.shape[1]):
        return False
    if beta is not None and (beta.device != x.device or beta.dtype != x.dtype or not _valid_param_shape(beta, x.shape[1])):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or alpha.requires_grad or (beta is not None and beta.requires_grad)):
        return False
    if x.numel() == 0:
        return True
    length = x.numel() // (x.shape[0] * x.shape[1])
    return length <= MAX_SNAKE_LENGTH


def snake(
    x: Tensor,
    alpha: Tensor,
    beta: Tensor | None = None,
    *,
    logscale: bool = False,
    eps: float = 1e-9,
) -> Tensor:
    """Compute Snake / SnakeBeta activation with a fused Triton kernel on CUDA."""
    if can_use_triton_snake(x, alpha, beta):
        assert _snake_cuda_op is not None
        assert _launch_snake_kernel is not None
        if torch.compiler.is_compiling():
            return _snake_cuda_op(x, alpha, beta, logscale, float(eps))
        return _launch_snake_kernel(x, alpha, beta, logscale, float(eps))
    return snake_eager(x, alpha, beta, logscale=logscale, eps=eps)


__all__ = [
    "HAS_TRITON",
    "MAX_SNAKE_LENGTH",
    "SNAKE_BLOCK_SIZE",
    "can_use_triton_snake",
    "snake",
    "snake_eager",
]
