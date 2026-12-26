"""Ascend specialization for the deterministic BiRefNet preprocessing pass."""

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from lightx2v.models.runners.trellis2.trellis2_runner import Trellis2Runner
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base import global_var


def _axis_indices(length, target, device):
    positions = torch.arange(target, device=device, dtype=torch.float32) * ((length - 1) / (target - 1))
    low = positions.int()
    return low, (low + 1).clamp_max(length - 1), positions - low.float()


def _resize_bilinear(image, size):
    """Match align_corners=True FP32 arithmetic without NPU advanced indexing."""
    batch, channels, height, width = image.shape
    out_height, out_width = size
    if (height, width) == (out_height, out_width):
        return image.clone()
    if height == width == 1:
        return image.expand(batch, channels, out_height, out_width).contiguous()

    # Group 32 rows per gather to avoid many short, strided NPU reads.
    # Keep the horizontal interpolation first to match PyTorch's rounding.
    left, right, wx = _axis_indices(width, out_width, image.device)
    top, bottom, wy = _axis_indices(height, out_height, image.device)
    group = 32 if batch * channels * height % 32 == 0 else 1
    rows = image.reshape(-1, group * width)
    offsets = torch.arange(group, device=image.device, dtype=torch.int32)[:, None] * width

    def columns(indices):
        return rows.index_select(1, (offsets + indices).flatten()).view(batch, channels, height, out_width)

    a, b = columns(left), columns(right)
    horizontal = a + (b - a) * wx
    a, b = horizontal.index_select(2, top), horizontal.index_select(2, bottom)
    return a + (b - a) * wy[:, None]


class _BiRefNetResize(TorchFunctionMode):
    """Intercept only BiRefNet's explicit-size bilinear calls in this thread."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.interpolate and len(args) == 1 and kwargs.get("mode") == "bilinear" and kwargs.get("align_corners") is True:
            image = args[0]
            size = kwargs.get("size")
            if (
                image.device.type == "npu"
                and image.dtype == torch.float32
                and image.ndim == 4
                and isinstance(size, (list, tuple))
                and len(size) == 2
                and min(size) > 1
                and kwargs.get("scale_factor") is None
                and not kwargs.get("antialias")
            ):
                return _resize_bilinear(image, size)
        return func(*args, **kwargs)


class _NpuBiRefNet(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, values):
        if torch.are_deterministic_algorithms_enabled():
            with _BiRefNetResize():
                return self.model(values)
        return self.model(values)


class AscendTrellis2Runner(Trellis2Runner):
    def init_modules(self):
        super().init_modules()
        if self.config.get("trellis2_optimize", True):
            self.encoder.rembg = _NpuBiRefNet(self.encoder.rembg).eval()


if global_var.PLATFORM == "ascend_npu" and RUNNER_REGISTER["trellis2"] is Trellis2Runner:
    RUNNER_REGISTER["trellis2"] = AscendTrellis2Runner
