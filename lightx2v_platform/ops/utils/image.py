# Copyright (c) Meta Platforms, Inc. and affiliates.
# See lightx2v/models/networks/vggt/LICENSE.txt.

"""Image operations with platform-selected implementations."""

from importlib import import_module

import torch
import torch.nn.functional as F

from lightx2v_platform.base import global_var
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

_MAX_INTERPOLATE_ELEMENTS = 1610612736


def get_image_ops():
    platform = PLATFORM_DEVICE_REGISTER[global_var.PLATFORM]
    return import_module(getattr(platform, "image_ops", __name__))


def _output_size(x, size, scale_factor):
    if size is None:
        return (int(x.shape[-2] * scale_factor), int(x.shape[-1] * scale_factor))
    return size


def _interpolation_elements(x, size):
    return size[0] * size[1] * x.shape[0] * x.shape[1]


def interpolate(x, size=None, scale_factor=None, mode="bilinear", align_corners=True):
    size = _output_size(x, size, scale_factor)
    input_elements = _interpolation_elements(x, size)
    if input_elements > _MAX_INTERPOLATE_ELEMENTS:
        chunks = torch.chunk(x, chunks=input_elements // _MAX_INTERPOLATE_ELEMENTS + 1, dim=0)
        interpolated_chunks = [F.interpolate(chunk, size=size, mode=mode, align_corners=align_corners) for chunk in chunks]
        return torch.cat(interpolated_chunks, dim=0).contiguous()
    return F.interpolate(x, size=size, mode=mode, align_corners=align_corners)


def position_embedding(width, height, channels, aspect_ratio, dtype, device, ratio=0.1):
    from vggt.heads.utils import create_uv_grid, position_grid_to_embed

    grid = create_uv_grid(width, height, aspect_ratio=aspect_ratio, dtype=dtype, device=device)
    embedding = position_grid_to_embed(grid, channels)
    return (embedding * ratio).permute(2, 0, 1)
