"""Device placement for the upstream SF3D extensions and UV padding."""

import torch.nn.functional as F

from lightx2v_platform.base.global_var import PLATFORM

# MetaX uses CUDA tensors but the texture baker is built without CUDA kernels.
UV_DEVICE = "cpu" if PLATFORM in ("cambricon_mlu", "ascend_npu") else None
BAKER_DEVICE = "cpu" if PLATFORM == "metax_cuda" else UV_DEVICE


def _fold_3x3(columns, height, width):
    """Sum overlapping 3x3 patches on Ascend without requiring col2im."""
    batch, channels, _ = columns.shape
    patches = columns.reshape(batch, channels // 9, 3, 3, height - 2, width - 2)
    result = columns.new_zeros((batch, channels // 9, height, width))
    for row in range(3):
        for col in range(3):
            result[:, :, row : row + height - 2, col : col + width - 2] += patches[:, :, row, col]
    return result


def fold_3x3(columns, height, width):
    if PLATFORM == "ascend_npu":
        return _fold_3x3(columns, height, width)
    return F.fold(columns, (height, width), (3, 3))
