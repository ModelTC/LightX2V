"""Request-local topology for fixed 2x TRELLIS.2 shape and texture subdivisions."""

import itertools

import torch

from .basic import SparseTensor

PLAN = "trellis2_parent_stencil"


def lookup_tables(device):
    # Child id uses x as low bit. Convolution offsets use z as low axis.
    bits = torch.tensor([[(v >> i) & 1 for i in range(3)] for v in range(8)], dtype=torch.int32)
    delta = torch.tensor(list(itertools.product((-1, 0, 1), repeat=3)), dtype=torch.int32)
    dest = bits[None, :, :] + delta[:, None, :]
    plane = ((dest // 2 + 1) * torch.tensor([9, 3, 1])).sum(2).int()
    slot = ((dest % 2) * torch.tensor([1, 2, 4])).sum(2).int()
    return bits.to(device), plane.to(device), slot.to(device)


def expand(parent, rows, children, tables):
    """Map each child offset through a parent row and an octant. Zero means absent."""
    _, plane, slot = tables
    count = parent.shape[1]
    n = len(rows)
    if not n or 27 * max(n, count) >= 2**31:
        raise ValueError("Expected nonempty subdivisions fitting int32 indices")
    directory = parent.new_zeros(8 * (count + 1))
    indices = torch.arange(1, n + 1, device=rows.device, dtype=torch.int32)
    directory.scatter_(0, (rows * 8 + children + 8).long(), indices)
    keys = torch.arange(27, device=rows.device, dtype=torch.int32)[:, None] * 8 + children
    src = plane.flatten().index_select(0, keys.flatten()).view(27, n) * count + rows
    blocks = parent.flatten().index_select(0, src.flatten())
    target = blocks * 8 + slot.flatten().index_select(0, keys.flatten())
    return directory.index_select(0, target).view(27, n)


class Subdivisions:
    def __init__(self):
        self.levels = {}
        self.tables = None

    def upsample(self, x, subdivision):
        mask = subdivision.feats
        if mask.shape != (len(x.coords), 8) or len(x.coords) >= 2**31 // 27:
            return None
        key = x._scale
        if key not in self.levels:
            parent = x.get_spatial_cache(PLAN)
            if parent is None:
                return None
            if self.tables is None:
                self.tables = lookup_tables(x.device)
            rows, children = mask.nonzero().int().T.contiguous().unbind()
            if not len(rows) or len(rows) >= 2**31 // 27:
                return None
            plan = expand(parent, rows, children, self.tables)
            pick = rows * 8 + children
            coords = x.coords.index_select(0, rows)
            coords[:, 1:] = coords[:, 1:] * 2 + self.tables[0].index_select(0, children)
            cache = {}
            self.levels[key] = (x.coords, mask, pick, coords, cache)
        else:
            prev, expected, pick, coords, cache = self.levels[key]
            if (prev is not x.coords and not torch.equal(prev, x.coords)) or (expected is not mask and not torch.equal(expected, mask)):
                return None
            plan = None
        features = x.feats.reshape(len(mask) * 8, -1).index_select(0, pick)
        shape = None if x._shape is None else torch.Size([x._shape[0], x._shape[1] // 8])
        y = SparseTensor(features, coords, shape, scale=tuple(s / 2 for s in key), spatial_cache=cache)
        if plan is not None:
            y.register_spatial_cache(PLAN, plan)
        return y
