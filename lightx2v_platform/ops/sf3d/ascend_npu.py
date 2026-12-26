"""FP32 texture processing for SF3D on Ascend."""

import os
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .base import PerCornerUnwrapper, SF3DOps


def fold_patches(columns, height, width):
    """Sum overlapping 3x3 patches on Ascend without col2im."""
    batch, channels, _ = columns.shape
    patches = columns.reshape(batch, channels // 9, 3, 3, height - 2, width - 2)
    result = columns.new_zeros((batch, channels // 9, height, width))
    for row in range(3):
        for col in range(3):
            result[:, :, row : row + height - 2, col : col + width - 2] += patches[:, :, row, col]
    return result


def _window_sum(x, padding=0):
    # Unit divisor is important: averaging followed by *9 rounds twice.
    return F.avg_pool2d(x, kernel_size=3, stride=1, padding=padding, divisor_override=1)


def dilate_fill(img, mask, iterations):
    """Dilate a binary UV mask and extend colors without im2col buffers."""
    height, width = img.shape[-2:]
    old = mask.float()
    counts = _window_sum(old, padding=1)
    for _ in range(iterations):
        # A binary 3x3 maximum is one iff the neighborhood count is positive.
        new = (counts > 0).float()
        means = _window_sum(img) / counts[:, :, 1:-1, 1:-1].clamp_min(1)
        # Only full windows contribute. Accumulate in the same kernel-offset
        # order as fold_patches. Another forward pool would reverse the FP32 sum.
        padded = F.pad(means, (2, 2, 2, 2))
        total = padded[:, :, 2:, 2:]
        for offset in reversed(range(8)):
            row, col = divmod(offset, 3)
            total = total + padded[:, :, row : row + height, col : col + width]
        counts = _window_sum(new, padding=1)
        filled = (total * new) / counts.clamp_min(1)
        img = torch.lerp(img, filled, new - old)
        old = new
    return img


class AscendOps(SF3DOps):
    uv_device = baker_device = "cpu"
    fold = staticmethod(fold_patches)

    def __init__(self):
        setting = os.getenv("LIGHTX2V_SF3D_ASCEND_FAST")
        enabled = setting == "1" if setting is not None else torch.npu.get_device_name().replace(" ", "") == "Ascend910B2C"
        if enabled:
            self.unwrapper = PerCornerUnwrapper
            self.dilate_fill = dilate_fill

    @staticmethod
    @contextmanager
    def precision():
        """Disable HF32 only for models that require full FP32 arithmetic."""
        conv, matmul = torch.npu.conv, torch.npu.matmul
        previous = conv.allow_hf32, matmul.allow_hf32
        try:
            conv.allow_hf32 = matmul.allow_hf32 = False
            yield
        finally:
            conv.allow_hf32, matmul.allow_hf32 = previous
