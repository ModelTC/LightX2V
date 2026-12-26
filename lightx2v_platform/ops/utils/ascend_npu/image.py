# Copyright (c) Meta Platforms, Inc. and affiliates.
# See lightx2v/models/networks/vggt/LICENSE.txt.

"""Ascend image operations avoiding AiCPU interpolation and trigonometry."""

import torch

from lightx2v_platform.ops.utils import image as torch_image

from .vggt import RotaryEmbedding2D, resize, resize_with_position

__all__ = ["RotaryEmbedding2D", "interpolate", "position_embedding", "resize_with_position", "scale_residual"]

scale_residual = torch_image.scale_residual

_position_embedding_cache = {}


def interpolate(x, size=None, scale_factor=None, mode="bilinear", align_corners=True):
    size = torch_image._output_size(x, size, scale_factor)
    if mode != "bilinear" or torch_image._interpolation_elements(x, size) > torch_image._MAX_INTERPOLATE_ELEMENTS:
        return torch_image.interpolate(x, size=size, mode=mode, align_corners=align_corners)
    if align_corners:
        result = resize(x, size)
        if result is not None:
            return result
    in_h, in_w = x.shape[-2:]
    out_h, out_w = size

    def axis_indices(input_size, output_size):
        if align_corners:
            scale = (input_size - 1) / max(output_size - 1, 1)
            coord = torch.arange(output_size, device=x.device, dtype=torch.float32) * scale
        else:
            scale = input_size / output_size
            coord = (torch.arange(output_size, device=x.device, dtype=torch.float32) + 0.5) * scale - 0.5
            coord = coord.clamp_min(0)
        lower = coord.floor().to(torch.long)
        upper = (lower + 1).clamp_max(input_size - 1)
        weight = (coord - lower.to(coord.dtype)).to(x.dtype)
        return lower, upper, weight

    y0, y1, wy = axis_indices(in_h, out_h)
    x0, x1, wx = axis_indices(in_w, out_w)
    top = torch.index_select(x, -2, y0)
    bottom = torch.index_select(x, -2, y1)
    rows = top + (bottom - top) * wy.view(1, 1, out_h, 1)
    left = torch.index_select(rows, -1, x0)
    right = torch.index_select(rows, -1, x1)
    return left + (right - left) * wx.view(1, 1, 1, out_w)


def position_embedding(width, height, channels, aspect_ratio, dtype, device, ratio=0.1):
    key = (width, height, channels, aspect_ratio, dtype, device, ratio)
    embedding = _position_embedding_cache.get(key)
    if embedding is None:
        embedding = torch_image.position_embedding(width, height, channels, aspect_ratio, dtype, torch.device("cpu"), ratio)
        embedding = embedding.to(device)
        _position_embedding_cache[key] = embedding
    return embedding
