"""A padded voxel grid for fixed-resolution, batch-one submanifold convolutions."""

import itertools
from functools import lru_cache
from pathlib import Path

import torch

OFFSETS = tuple(itertools.product(range(3), repeat=3))


@lru_cache
def kernel_path(platform, name):
    return Path(__file__).resolve().parents[3] / "lightx2v_kernel" / platform / "trellis2" / name


class GridDecoder:
    """Share the five index tables across shape and texture within one request."""

    heads = None

    def __init__(self):
        self.levels = {}

    def upsample(self, x, subdivision):
        return None

    def stencil(self, grid, keys, side):
        return torch.stack([grid.index_select(0, keys + (i - 1) * side * side + (j - 1) * side + k - 1) for i, j, k in OFFSETS])

    def neighbors(self, coords, resolution):
        entry = self.levels.get(resolution)
        if entry is not None and (entry[0] is coords or torch.equal(entry[0], coords)):
            return entry[1]
        if not bool(((coords[:, 0] == 0) & (coords[:, 1:] >= 0).all(1) & (coords[:, 1:] < resolution).all(1)).all()):
            return None
        n = len(coords)
        side = resolution + 2
        x, y, z = coords[:, 1:].unbind(1)
        keys = ((x + 1) * side + y + 1) * side + z + 1
        grid = torch.full((side**3,), n, dtype=torch.int32, device=coords.device)
        grid.scatter_(0, keys.long(), torch.arange(n, dtype=torch.int32, device=coords.device))
        indices = self.stencil(grid, keys, side)
        self.levels[resolution] = (coords, indices)
        return indices

    def conv(self, op, x, features, output):
        coords = x.coords
        resolution = 32 / x._scale[0]
        if (
            op.backend != self.backend
            or coords.device.type != self.device
            or coords.device != features.device
            or coords.dtype != torch.int32
            or coords.shape[1] != 4
            or resolution not in (32, 64, 128, 256, 512)
            or not 0 < len(coords) < 2**24
        ):
            return None
        indices = self.neighbors(coords, int(resolution))
        if indices is None:
            return None
        padded = torch.cat([features, features.new_zeros(1, features.size(1))])
        for index, (i, j, k) in enumerate(OFFSETS):
            src = features if index == 13 else padded.index_select(0, indices[index])
            output.add_(src @ op.weight[:, i, j, k, :].T)
        if op.bias is not None:
            output.add_(op.bias)
        return x.replace(output)
