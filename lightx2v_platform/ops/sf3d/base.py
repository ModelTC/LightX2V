"""Shared SF3D texture operations and placement for the upstream geometry extensions."""

from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from uv_unwrapper import Unwrapper


class PerCornerUnwrapper(Unwrapper):
    def _get_unique_face_uv(self, uv):
        # Mesh.unwrap_uv immediately expands the UVs back into triangle corners.
        corners = uv.reshape(-1, 2)
        indices = torch.arange(corners.shape[0], device=uv.device).reshape(-1, 3)
        return corners, indices


class SF3DOps:
    uv_device = baker_device = None
    unwrapper = Unwrapper
    precision = nullcontext
    corner_frame = None

    def background_session(self, device):
        import rembg

        return rembg.new_session(providers=["CPUExecutionProvider"])

    def run(self, name, fn, *inputs):
        return fn(*inputs)

    def order_edges(self, edges):
        return edges.sort(dim=1).values

    def rasterize(self, baker, uv, faces, resolution):
        return baker.rasterize(uv, faces, resolution)

    def texture_encoder(self, resolution, device, batch_size):
        return self.encode_texture

    def encode_texture(self, image, mask, normal):
        padded = self.dilate_fill(image, mask, image.size(-1) // 150)
        pixels = padded[0].permute(1, 2, 0).contiguous().cpu().numpy()
        dither = np.random.rand(*pixels[..., :1].shape).astype(np.float32) - 0.5
        if normal:
            dither *= np.all(pixels == (0.5, 0.5, 1.0), axis=-1, keepdims=True)
        return np.clip(np.floor(256.0 * pixels + dither), 0, 255).astype(np.uint8)

    def fold(self, columns, height, width):
        return F.fold(columns, (height, width), (3, 3))

    def dilate_fill(self, image, mask, iterations):
        height, width = image.shape[-2:]
        old = mask.float()
        kernel = old.new_ones((1, 1, 3, 3))
        for _ in range(iterations):
            new = F.max_pool2d(old, 3, 1, 1)
            colors = F.unfold(image, 3).view(1, 3, 9, -1)
            valid = F.unfold(old, 3).view(1, 1, 9, -1)
            means = colors.sum(dim=2) / valid.sum(dim=2).clamp_min(1)
            windows = means.unsqueeze(2) * F.unfold(new, 3).view(1, 1, 9, -1)
            counts = F.conv2d(new, kernel, padding=1)
            filled = self.fold(windows.view(1, 27, -1), height, width) / counts.clamp_min(1)
            image = torch.lerp(image, filled, new - old)
            old = new
        return image
