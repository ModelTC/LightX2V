"""Device placement for the upstream SF3D extensions and UV padding."""

import os

import torch
import torch.nn.functional as F
from uv_unwrapper import Unwrapper as _Unwrapper

from lightx2v_platform.base.global_var import PLATFORM

# MetaX uses CUDA tensors but the texture baker is built without CUDA kernels.
UV_DEVICE = "cpu" if PLATFORM in ("cambricon_mlu", "ascend_npu") else None
BAKER_DEVICE = "cpu" if PLATFORM == "metax_cuda" else UV_DEVICE
MLU_FAST = False
if PLATFORM == "cambricon_mlu":
    setting = os.getenv("SF3D_MLU_FAST")
    MLU_FAST = setting == "1" if setting is not None else "MLU590" in torch.mlu.get_device_name(0)

ASCEND_FAST = False
if PLATFORM == "ascend_npu":
    setting = os.getenv("LIGHTX2V_SF3D_ASCEND_FAST")
    ASCEND_FAST = setting == "1" if setting is not None else torch.npu.get_device_name().replace(" ", "") == "Ascend910B2C"


class _PerCornerUnwrapper(_Unwrapper):
    def _get_unique_face_uv(self, uv):
        # Mesh.unwrap_uv immediately expands the UVs back into triangle corners.
        corners = uv.reshape(-1, 2)
        indices = torch.arange(corners.shape[0], device=uv.device).reshape(-1, 3)
        return corners, indices


Unwrapper = _PerCornerUnwrapper if PLATFORM == "cambricon_mlu" or ASCEND_FAST else _Unwrapper


def _fold_3x3(columns, height, width):
    """Sum overlapping 3x3 patches on Ascend and MLU without col2im."""
    batch, channels, _ = columns.shape
    patches = columns.reshape(batch, channels // 9, 3, 3, height - 2, width - 2)
    result = columns.new_zeros((batch, channels // 9, height, width))
    for row in range(3):
        for col in range(3):
            result[:, :, row : row + height - 2, col : col + width - 2] += patches[:, :, row, col]
    return result


def fold_3x3(columns, height, width):
    if PLATFORM in ("ascend_npu", "cambricon_mlu"):
        return _fold_3x3(columns, height, width)
    return F.fold(columns, (height, width), (3, 3))


def create_background_session(device):
    import rembg

    session = rembg.new_session(providers=["CPUExecutionProvider"])
    if PLATFORM == "cambricon_mlu":
        from .sf3d_rembg import MLUBackground

        session.inner_session = MLUBackground(session, device)
    return session


def _box_sum(x):
    """Valid 3x3 neighborhood sum without an im2col buffer."""
    vertical = x[:, :, :-2] + x[:, :, 1:-1] + x[:, :, 2:]
    return vertical[:, :, :, :-2] + vertical[:, :, :, 1:-1] + vertical[:, :, :, 2:]


def _mlu_dilate_fill(img, mask, iterations):
    """Run the same UV expansion in FP32 with packed RGB and mask reductions."""
    old_mask = mask.float()
    for _ in range(iterations):
        new_mask = F.max_pool2d(old_mask, 3, 1, 1)
        sums = _box_sum(torch.cat((img, old_mask), dim=1))
        centers = sums[:, :3] / sums[:, 3:].clamp_min(1)

        # Only interior pixels are window centers. The second sum accumulates
        # overlapping windows and counts neighboring mask pixels at the border.
        padded = F.pad(centers, (1, 1, 1, 1))
        packed = F.pad(torch.cat((padded, new_mask), dim=1), (1, 1, 1, 1))
        totals = _box_sum(packed)
        filled = (totals[:, :3] * new_mask) / totals[:, 3:].clamp_min(1)
        img = torch.lerp(img, filled, new_mask - old_mask)
        old_mask = new_mask
    return img


UV_PADDING = _mlu_dilate_fill if PLATFORM == "cambricon_mlu" else None
if ASCEND_FAST:
    from .sf3d_ascend import dilate_fill

    UV_PADDING = dilate_fill
