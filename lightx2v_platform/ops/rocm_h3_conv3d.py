# SPDX-License-Identifier: Apache-2.0
"""Opt-in FP16 implicit GEMM for MiniMax-H3 causal video convolutions on gfx1151."""

from functools import lru_cache
from pathlib import Path

import torch
from loguru import logger

# (input channels, output channels, frames, height, width). Each tile has
# 128 output positions and 128 output channels, with no partial stores.
_SHAPES = {
    (128, 128, 17, 256, 224),
    (128, 256, 17, 128, 112),
    (256, 256, 17, 128, 112),
    (256, 256, 9, 64, 56),
    (256, 512, 5, 32, 28),
    (512, 512, 5, 32, 28),
}


@lru_cache(None)
def _kernels(device):
    if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1151":
        return None
    try:
        source = Path(__file__).with_suffix(".hip").read_text(encoding="utf-8")
        return tuple(torch.cuda._compile_kernel(source, name, nvcc_options=["-O3", "-ffp-contract=off"]) for name in ("prepare", "conv3d"))
    except (OSError, RuntimeError, AttributeError) as error:
        logger.warning(f"MiniMax-H3 HIPRTC kernels unavailable, using PyTorch Conv3d: {error}")
        return None


def causal_conv3d(layer, x):
    """Return None to let the original module handle padding and convolution."""
    if not torch.version.hip or not x.is_cuda or torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.backends.cudnn.enabled:
        return None
    if x.ndim != 5 or x.shape[0] != 1 or x.dtype != torch.float16 or not x.is_contiguous():
        return None
    _, channels, frames, height, width = x.shape
    n = layer.out_channels
    if (channels, n, frames, height, width) not in _SHAPES:
        return None
    weight, bias = layer.weight, layer.bias
    if (
        weight.shape != (n, channels, 3, 3, 3)
        or layer.stride != (1, 1, 1)
        or layer.dilation != (1, 1, 1)
        or layer.groups != 1
        or layer.spatial_padding_mode != "reflect"
        or layer.spatial_padding != 1
        or layer.temporal_padding != 2
        or bias is None
        or weight.dtype != x.dtype
        or bias.dtype != x.dtype
        or weight.device != x.device
        or bias.device != x.device
        or not bias.is_contiguous()
    ):
        return None

    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        kernels = _kernels(x.device)
        if kernels is None:
            return None
        prepare, conv = kernels
        m, k = frames * height * width, channels * 27
        padded = x.new_empty((channels, frames + 2, height + 2, width + 2))
        offsets = x.new_empty(k, dtype=torch.int32)
        output = x.new_empty((1, n, frames, height, width))
        # Pack the live weight so CPU offload and parameter updates never leave a stale GPU copy.
        packed = weight.reshape(n // 128, 128, k // 16, 16).transpose(1, 2).contiguous()
        size = padded.numel()
        prepare(grid=((size + 255) // 256, 1, 1), block=(256, 1, 1), args=[x, padded, offsets, frames, height, width, size, k])
        conv(grid=(m // 128, n // 128, 1), block=(128, 1, 1), args=[padded, packed, output, bias, offsets, height, width, m, k])
        return output
