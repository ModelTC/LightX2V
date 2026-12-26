"""MLU590 graph capture, mesh processing and texture packing for SF3D."""

import os
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from ..base import PerCornerUnwrapper, SF3DOps
from .host.geometry import raster
from .pack import prepare_noise, quantize


class _Graph:
    def __init__(self, fn, args):
        self.args = tuple(a.clone(memory_format=torch.preserve_format) for a in args)
        self.signature = self._signature(args)
        self.stream = torch.mlu.current_stream()
        side = torch.mlu.Stream()
        side.wait_stream(self.stream)
        with torch.mlu.stream(side):
            for _ in range(3):
                fn(*self.args)
        self.stream.wait_stream(side)
        torch.mlu.synchronize()
        self.graph = torch.mlu.MLUGraph()
        with torch.mlu.graph(self.graph, stream=side):
            self.output = fn(*self.args)

    @staticmethod
    def _signature(args):
        return tuple((a.shape, a.dtype, a.device, a.stride()) for a in args)

    def __call__(self, fn, *args):
        if torch.mlu.current_stream() != self.stream or self.signature != self._signature(args):
            return fn(*args)
        for dst, a in zip(self.args, args):
            dst.copy_(a)
        self.graph.replay()
        return self.output


def _box_sum(x):
    """Valid 3x3 neighborhood sum without an im2col buffer."""
    vertical = x[:, :, :-2] + x[:, :, 1:-1] + x[:, :, 2:]
    return vertical[:, :, :, :-2] + vertical[:, :, :, 1:-1] + vertical[:, :, :, 2:]


def dilate_fill(img, mask, iterations):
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


def _corner_frame(vertices, uvs):
    # After seam expansion every vertex belongs to one face.
    v0, v1, v2 = vertices.view(-1, 3, 3).unbind(1)
    t0, t1, t2 = uvs.view(-1, 3, 2).unbind(1)
    p, q = v1 - v0, v2 - v0
    a, b = t1 - t0, t2 - t0
    normal = torch.cross(p, q, dim=-1)
    default = normal.new_tensor([0.0, 0.0, 1.0])
    normal = F.normalize(torch.where(torch.sum(normal * normal, dim=-1, keepdim=True) > 1e-20, normal, default), dim=1)
    denominator = (a[:, :1] * b[:, 1:2] - a[:, 1:2] * b[:, :1]).clip(1e-6)
    tangent = F.normalize((p * b[:, 1:2] - q * a[:, 1:2]) / denominator, dim=1)
    tangent = F.normalize(tangent - torch.sum(tangent * normal, dim=-1, keepdim=True) * normal, dim=1)
    return tuple(t[:, None, :].expand(-1, 3, -1).reshape(-1, 3) for t in (normal, tangent))


class MLUOps(SF3DOps):
    uv_device = baker_device = "cpu"
    unwrapper = PerCornerUnwrapper
    dilate_fill = staticmethod(dilate_fill)

    def __init__(self, device):
        setting = os.getenv("SF3D_MLU_FAST")
        self.enabled = setting == "1" if setting is not None else "MLU590" in torch.mlu.get_device_name(device)
        root = Path(__file__).parent
        self.capture = self.enabled and os.getenv("SF3D_MLU_GRAPH", "1") == "1" and hasattr(torch.mlu, "MLUGraph")
        self.graphs = {}
        if self.enabled and os.getenv("SF3D_MLU_CORNERS", "1") == "1":
            self.corner_frame = _corner_frame
        self.use_raster = self.enabled and os.getenv("SF3D_MLU_RASTER", "1") == "1" and (root / "host/sf_geometry.so").is_file()
        self.use_pack = self.enabled and os.getenv("SF3D_MLU_PACK", "1") == "1" and (root / "texture.so").is_file()
        self.overlap = os.getenv("SF3D_MLU_OVERLAP", "1") == "1"

    def background_session(self, device):
        from .rembg import MLUBackground

        session = super().background_session(device)
        session.inner_session = MLUBackground(session, device, self)
        return session

    def run(self, name, fn, *inputs):
        if not self.capture:
            return fn(*inputs)
        if name not in self.graphs:
            self.graphs[name] = _Graph(fn, inputs)
        return self.graphs[name](fn, *inputs)

    def order_edges(self, edges):
        if not self.enabled:
            return super().order_edges(edges)
        a, b = edges.unbind(-1)
        return torch.stack((torch.minimum(a, b), torch.maximum(a, b)), dim=-1)

    def rasterize(self, baker, uv, faces, resolution):
        if self.use_raster and resolution == 1024:
            return raster(uv, faces, resolution)
        return baker.rasterize(uv, faces, resolution)

    def texture_encoder(self, resolution, device, batch_size):
        if not self.use_pack or resolution != 1024:
            return self.encode_texture
        pack = prepare_noise(device) if self.overlap and batch_size == 1 else quantize
        return partial(_pack_texture, pack)


def _pack_texture(pack, image, mask, normal):
    padded = dilate_fill(image, mask, image.size(-1) // 150)
    return pack(padded[0], normal)
