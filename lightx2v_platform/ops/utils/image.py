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


class RotaryEmbedding2D:
    """Share FP32 coefficients across frame and global attention within a request."""

    def __init__(self, positions, frequencies):
        self.cos, self.sin = (F.embedding(positions, table).flatten(-2) for table in frequencies)

    def prepare_qkv(self, q, k, v, q_norm, k_norm):
        return self._rotate_qk(q_norm(q.float()), k_norm(k.float()), v)

    def _rotate_qk(self, q, k, v):
        batch, _, tokens, dim = q.shape
        cos = self.cos.view(batch, 1, tokens, dim)
        sin = self.sin.view(batch, 1, tokens, dim)

        def rotate(x):
            first, second = x.unflatten(-1, (2, 2, -1)).unbind(-2)
            rotated = torch.stack((-second, first), dim=-2).flatten(-3)
            return (x * cos + rotated * sin).to(v.dtype).transpose(1, 2).contiguous()

        return rotate(q), rotate(k), v.transpose(1, 2).contiguous()


def scale_residual(x, branch, gamma):
    return x + branch * gamma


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


def position_grid_to_embed(pos_grid: torch.Tensor, embed_dim: int, omega_0: float = 100) -> torch.Tensor:
    """Convert 2D position grid (HxWx2) to sinusoidal embeddings (HxWxC)"""
    (H, W, grid_dim) = pos_grid.shape
    assert grid_dim == 2
    pos_flat = pos_grid.reshape(-1, grid_dim)
    emb_x = make_sincos_pos_embed(embed_dim // 2, pos_flat[:, 0], omega_0=omega_0)
    emb_y = make_sincos_pos_embed(embed_dim // 2, pos_flat[:, 1], omega_0=omega_0)
    emb = torch.cat([emb_x, emb_y], dim=-1)
    return emb.view(H, W, embed_dim)


def make_sincos_pos_embed(embed_dim: int, pos: torch.Tensor, omega_0: float = 100) -> torch.Tensor:
    """This function generates a 1D positional embedding from a given grid using sine and cosine functions."""
    assert embed_dim % 2 == 0
    device = pos.device
    omega = torch.arange(embed_dim // 2, dtype=torch.float32 if device.type == "mps" else torch.double, device=device)
    omega /= embed_dim / 2.0
    omega = 1.0 / omega_0**omega
    pos = pos.reshape(-1)
    out = torch.einsum("m,d->md", pos, omega)
    emb_sin = torch.sin(out)
    emb_cos = torch.cos(out)
    emb = torch.cat([emb_sin, emb_cos], dim=1)
    return emb.float()


def create_uv_grid(width: int, height: int, aspect_ratio: float = None, dtype: torch.dtype = None, device: torch.device = None) -> torch.Tensor:
    """Create a normalized UV grid of shape (width, height, 2)."""
    if aspect_ratio is None:
        aspect_ratio = float(width) / float(height)
    diag_factor = (aspect_ratio**2 + 1.0) ** 0.5
    span_x = aspect_ratio / diag_factor
    span_y = 1.0 / diag_factor
    left_x = -span_x * (width - 1) / width
    right_x = span_x * (width - 1) / width
    top_y = -span_y * (height - 1) / height
    bottom_y = span_y * (height - 1) / height
    x_coords = torch.linspace(left_x, right_x, steps=width, dtype=dtype, device=device)
    y_coords = torch.linspace(top_y, bottom_y, steps=height, dtype=dtype, device=device)
    (uu, vv) = torch.meshgrid(x_coords, y_coords, indexing="xy")
    uv_grid = torch.stack((uu, vv), dim=-1)
    return uv_grid


def position_embedding(width, height, channels, aspect_ratio, dtype, device, ratio=0.1):
    grid = create_uv_grid(width, height, aspect_ratio=aspect_ratio, dtype=dtype, device=device)
    embedding = position_grid_to_embed(grid, channels)
    return (embedding * ratio).permute(2, 0, 1)
