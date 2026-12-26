"""FP32 texture processing for SF3D on Ascend."""

import torch
import torch.nn.functional as F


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
        # order as _fold_3x3. Another forward pool would reverse the FP32 sum.
        padded = F.pad(means, (2, 2, 2, 2))
        total = padded[:, :, 2:, 2:]
        for row, col in ((2, 1), (2, 0), (1, 2), (1, 1), (1, 0), (0, 2), (0, 1), (0, 0)):
            total = total + padded[:, :, row : row + height, col : col + width]
        counts = _window_sum(new, padding=1)
        filled = (total * new) / counts.clamp_min(1)
        img = torch.lerp(img, filled, new - old)
        old = new
    return img
