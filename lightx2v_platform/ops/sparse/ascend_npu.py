import itertools

import torch

from lightx2v.common.ops.sparse.basic import SparseTensor

PLAN = "trellis2_parent_stencil"
ZERO_ROWS = 384
STRIPES = "trellis2_ascend_stripes"


def _convolve(op, x, features, output, indices, *, padded=False):
    # Preserve the three-offset reduction order for both neighbor layouts.
    channels = features.shape[1]
    weights = op.weight.permute(1, 2, 3, 4, 0).reshape(-1, channels, op.out_channels)
    source = torch.cat((features, features.new_zeros(ZERO_ROWS, channels))) if padded else features
    for start in range(0, len(indices), 3):
        rows = indices[start : start + 3]
        lookup = rows if padded else rows.clamp_min(0)
        gathered = source.index_select(0, lookup.flatten()).view(len(rows), len(features), channels)
        if not padded:
            gathered.mul_((rows >= 0).to(dtype=gathered.dtype).unsqueeze(-1))
        output.add_(torch.bmm(gathered, weights[start : start + 3]).sum(0))
        del gathered
    if op.bias is not None:
        output.add_(op.bias)
    return x.replace(output)


def submanifold_conv3d(op, x, features, output):
    key = ("ascend_submanifold", op.kernel_size, op.dilation, op.neighbor_map)
    indices = x.get_spatial_cache(key)
    if indices is None:
        neighbors = op.neighbor_map(x.coords.to(features.device), op.kernel_size, op.dilation)
        indices = torch.stack([rows for _, rows in neighbors]).to(features.device)
        x.register_spatial_cache(key, indices)
    return _convolve(op, x, features, output, indices)


def _striped_indices(plan):
    # Spread missing neighbors across the padded zero rows.
    n = plan.shape[1]
    lanes = torch.arange(n, device=plan.device, dtype=torch.int32) % ZERO_ROWS
    return torch.where(plan > 0, plan - 1, lanes + n)


def _lookup_tables(device):
    # Child id uses x as low bit. Convolution offsets use z as low axis.
    bits = torch.tensor([[(v >> i) & 1 for i in range(3)] for v in range(8)], dtype=torch.int32)
    delta = torch.tensor(list(itertools.product((-1, 0, 1), repeat=3)), dtype=torch.int32)
    dest = bits[None, :, :] + delta[:, None, :]
    plane = ((dest // 2 + 1) * torch.tensor([9, 3, 1])).sum(2).int()
    slot = ((dest % 2) * torch.tensor([1, 2, 4])).sum(2).int()
    return bits.to(device), plane.to(device), slot.to(device)


def _expand_stencil(parent, rows, children, tables):
    """Map each child offset through a parent row and an octant. Zero means absent."""
    _, plane, slot = tables
    count = parent.shape[1]
    n = len(rows)
    directory = parent.new_zeros(8 * (count + 1))
    indices = torch.arange(1, n + 1, device=rows.device, dtype=torch.int32)
    directory.scatter_(0, (rows * 8 + children + 8).long(), indices)
    keys = torch.arange(27, device=rows.device, dtype=torch.int32)[:, None] * 8 + children
    src = plane.flatten().index_select(0, keys.flatten()).view(27, n) * count + rows
    blocks = parent.flatten().index_select(0, src.flatten())
    target = blocks * 8 + slot.flatten().index_select(0, keys.flatten())
    return directory.index_select(0, target).view(27, n)


class Trellis2Decoder:
    """Reuse parent stencils when shape and texture share the same subdivision masks."""

    flat_attention = True
    heads = None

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
                self.tables = _lookup_tables(x.device)
            rows, children = mask.nonzero().int().T.contiguous().unbind()
            if not len(rows) or len(rows) >= 2**31 // 27:
                return None
            plan = _expand_stencil(parent, rows, children, self.tables)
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

    def conv(self, op, x, features, output):
        if op.backend != "torch" or features.device.type != "npu" or not 0 < len(features) < 2**31 // 27:
            return None
        indices = x.get_spatial_cache(STRIPES)
        if indices is None:
            plan = x.get_spatial_cache(PLAN)
            if plan is None:
                if x._scale != (1, 1, 1):
                    return None
                neighbors = op.neighbor_map(x.coords, op.kernel_size, op.dilation)
                plan = torch.stack([v.to(device=features.device, dtype=torch.int32) for _, v in neighbors]) + 1
                x.register_spatial_cache(PLAN, plan)
            indices = _striped_indices(plan)
            x.register_spatial_cache(STRIPES, indices)

        return _convolve(op, x, features, output, indices, padded=True)
