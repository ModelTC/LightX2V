import ctypes
from functools import lru_cache

import torch

from .grid import GridDecoder, kernel_path


@lru_cache
def _stencil():
    path = kernel_path("cambricon_mlu", "trellis_stencil.so")
    if not path.is_file():
        return None
    fn = ctypes.CDLL(str(path)).launch_stencil
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


class Trellis2Decoder(GridDecoder):
    backend = "torch"
    device = "mlu"
    flat_attention = False

    def __init__(self):
        super().__init__()
        self.children = {}
        self.bits = None

    def upsample(self, x, subdivision):
        from lightx2v.common.ops.sparse.basic import SparseTensor

        mask = subdivision.feats
        if (
            x.coords.device.type != "mlu"
            or x.coords.dtype != torch.int32
            or mask.shape != (len(x.coords), 8)
            or mask.dtype != torch.bool
            or not 0 < len(mask) < 2**28
            or torch.is_grad_enabled()
        ):
            return None
        # Reuse one int32 mapping across residual and decoder branches.
        # The per-request plan owns the coordinates and masks until decoding ends.
        key = x._scale
        entry = self.children.get(key)
        if entry is None:
            if self.bits is None:
                self.bits = torch.tensor([[(v >> i) & 1 for i in range(3)] for v in range(8)], dtype=torch.int32, device=x.device)
            parents, slots = mask.nonzero().int().T.contiguous().unbind()
            pick = parents * 8 + slots
            coords = x.coords.index_select(0, parents)
            coords[:, 1:] = coords[:, 1:] * 2 + self.bits.index_select(0, slots)
            self.children[key] = (x.coords, mask, pick, coords)
        else:
            prev, expected, pick, coords = entry
            if (prev is not x.coords and not torch.equal(prev, x.coords)) or (expected is not mask and not torch.equal(expected, mask)):
                return None
        features = x.feats.reshape(len(mask) * 8, -1).index_select(0, pick)
        shape = None if x._shape is None else torch.Size([x._shape[0], x._shape[1] // 8])
        return SparseTensor(features, coords, shape, scale=tuple(s / 2 for s in key))

    def stencil(self, grid, keys, side):
        with torch.mlu.device(keys.device):
            fn = _stencil()
            if fn is None or "590" not in torch.mlu.get_device_name(keys.device.index):
                return super().stencil(grid, keys, side)
            # BANG gather expects byte offsets into the int32 grid.
            offsets = (keys * 4).contiguous()
            out = grid.new_empty((27, len(keys)))
            status = fn(grid.data_ptr(), offsets.data_ptr(), out.data_ptr(), len(keys), side, torch.mlu.current_stream().mlu_stream)
            if status:
                raise RuntimeError(f"MLU stencil launch failed with status {status}")
            return out
