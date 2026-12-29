from enum import Enum

import torch
from torch import nn

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

try:
    import torch_npu
except Exception:
    torch_npu = None

# Plain linear NPU formats: ACL_FORMAT_NCHW (0), ACL_FORMAT_ND (2), and 5D ACL_FORMAT_NCDHW (30).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_SUPPORTED_CHANNELS = frozenset({64, 128, 256, 512, 1024})
_GRID_CAP_CACHE: dict[tuple[str, int], int] = {}


if _TRITON_AVAILABLE:

    @triton.jit
    def _pixel_norm_ada_silu_kernel(
        x_ptr,
        scale_ptr,
        shift_ptr,
        y_ptr,
        num_slices,
        pixels,
        eps,
        C: tl.constexpr,
        BLOCK_P: tl.constexpr,
        HAS_ADA: tl.constexpr,
        ACT_SILU: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        nprogs = tl.num_programs(0).to(tl.int64)
        zero64 = tl.full((), 0, tl.int64)
        num_slices = zero64 + num_slices
        pixels = zero64 + pixels
        p_blocks = tl.cdiv(pixels, BLOCK_P)
        total_tasks = num_slices * p_blocks
        offs_c = tl.arange(0, C).to(tl.int64)
        offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
        c_pixels = C * pixels

        for task in range(pid, total_tasks, nprogs):
            s = task // p_blocks
            pb = task % p_blocks
            p_idx = pb * BLOCK_P + offs_p
            p_mask = p_idx < pixels
            base = s * c_pixels + offs_c[:, None] * pixels + p_idx[None, :]
            x = tl.load(x_ptr + base, mask=p_mask[None, :], other=0.0).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / C) + eps)
            val = (x * inv[None, :]).to(y_ptr.dtype.element_ty)
            if HAS_ADA:
                sc = tl.load(scale_ptr + s * C + offs_c).to(tl.float32)
                sh = tl.load(shift_ptr + s * C + offs_c).to(tl.float32)
                val = (val.to(tl.float32) * (1.0 + sc[:, None]) + sh[:, None]).to(y_ptr.dtype.element_ty)
            if ACT_SILU:
                vf = val.to(tl.float32)
                val = (vf / (1.0 + tl.exp(-vf))).to(y_ptr.dtype.element_ty)
            tl.store(y_ptr + base, val, mask=p_mask[None, :])


def _get_grid_cap(device: torch.device) -> int:
    idx = device.index if device.index is not None else 0
    key = (device.type, idx)
    cached = _GRID_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    cap = 128
    if device.type == "npu":
        try:
            props = triton.runtime.driver.active.utils.get_device_properties(idx)
            cap = max(1, int(props.get("num_vectorcore", 48)))
        except Exception:
            cap = 48
    elif device.type == "cuda":
        try:
            cap = max(1, torch.cuda.get_device_properties(idx).multi_processor_count * 4)
        except Exception:
            cap = 128
    _GRID_CAP_CACHE[key] = cap
    return cap


def _is_plain_npu_layout(x: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    try:
        return int(torch_npu.get_npu_format(x)) in _PLAIN_NPU_FORMATS
    except Exception:
        return False


def try_fused_pixel_norm(
    x: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    silu: bool = False,
) -> torch.Tensor | None:
    """Fused 1-pass Triton PixelNorm (+ optional AdaLN scale/shift + SiLU) on CUDA and Ascend NPU."""
    if (
        not _TRITON_AVAILABLE
        or x.device.type not in ("cuda", "npu")
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or x.ndim not in (4, 5)
        or not x.is_contiguous()
        or x.numel() == 0
        or x.shape[1] not in _SUPPORTED_CHANNELS
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return None

    if x.device.type == "npu" and not _is_plain_npu_layout(x):
        return None

    b, c = x.shape[0], x.shape[1]
    has_ada = scale is not None or shift is not None
    if has_ada:
        if scale is None or shift is None:
            return None
        if scale.device != x.device or shift.device != x.device:
            return None
        if scale.dtype != x.dtype or shift.dtype != x.dtype:
            return None
        expected = (b, c) + (1,) * (x.ndim - 2)
        if scale.shape != expected or shift.shape != expected:
            return None
        sc_flat = scale.reshape(b, c).contiguous()
        sh_flat = shift.reshape(b, c).contiguous()
    else:
        sc_flat = x
        sh_flat = x

    pixels = x.numel() // (b * c)
    if x.device.type == "npu":
        # Keep C * BLOCK_P <= 8192 elements so FP32 UB tiles stay bounded on Ascend A2/A5.
        block_p = max(8, min(64, 8192 // c))
    else:
        block_p = 64 if c <= 128 else (32 if c <= 256 else 16)

    out = torch.empty_like(x)
    total_tasks = b * triton.cdiv(pixels, block_p)
    grid = (min(_get_grid_cap(x.device), total_tasks),)
    _pixel_norm_ada_silu_kernel[grid](
        x,
        sc_flat,
        sh_flat,
        out,
        b,
        pixels,
        float(eps),
        C=c,
        BLOCK_P=block_p,
        HAS_ADA=has_ada,
        ACT_SILU=silu,
    )
    return out


class NormType(Enum):
    """Normalization layer types: GROUP (GroupNorm) or PIXEL (per-location RMS norm)."""

    GROUP = "group"
    PIXEL = "pixel"


class PixelNorm(nn.Module):
    """
    Per-pixel (per-location) RMS normalization layer.
    For each element along the chosen dimension, this layer normalizes the tensor
    by the root-mean-square of its values across that dimension:
        y = x / sqrt(mean(x^2, dim=dim, keepdim=True) + eps)
    """

    def __init__(self, dim: int = 1, eps: float = 1e-8) -> None:
        """
        Args:
            dim: Dimension along which to compute the RMS (typically channels).
            eps: Small constant added for numerical stability.
        """
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMS normalization along the configured dimension.
        """
        if self.dim == 1:
            fused = try_fused_pixel_norm(x, self.eps, silu=False)
            if fused is not None:
                return fused
        # Compute mean of squared values along `dim`, keep dimensions for broadcasting.
        mean_sq = torch.mean(x**2, dim=self.dim, keepdim=True)
        # Normalize by the root-mean-square (RMS).
        rms = torch.sqrt(mean_sq + self.eps)
        return x / rms


def build_normalization_layer(in_channels: int, *, num_groups: int = 32, normtype: NormType = NormType.GROUP) -> nn.Module:
    """
    Create a normalization layer based on the normalization type.
    Args:
        in_channels: Number of input channels
        num_groups: Number of groups for group normalization
        normtype: Type of normalization: "group" or "pixel"
    Returns:
        A normalization layer
    """
    if normtype == NormType.GROUP:
        return torch.nn.GroupNorm(num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True)
    if normtype == NormType.PIXEL:
        return PixelNorm(dim=1, eps=1e-6)
    raise ValueError(f"Invalid normalization type: {normtype}")
