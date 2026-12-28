# SPDX-License-Identifier: Apache-2.0
"""Lossless transfer of offloaded MAGI-2 BF16 experts."""

import numpy as np
import torch

from lightx2v.common.ops.tensor.tensor import DefaultTensor
from lightx2v.common.ops.utils import resolve_block_name

# Per tile, two BF16 words become two sign/mantissa bytes and a shared exponent byte.
TILE = 128 * 1024**2
BASE = 109


def encode_tile(source, payload):
    words = source.view(torch.int16).numpy().view(np.uint16)
    n = words.size
    codes = payload.numpy()
    half = n // 2
    exponent = (words >> 7).astype(np.uint8) - BASE
    escapes = np.flatnonzero(exponent >= 15).astype(np.int32)
    if len(escapes) > n // 128:
        return (source if source.is_pinned() else source.pin_memory(),)
    exponent[escapes] = 15
    codes[:n] = (words & 127) | ((words >> 8) & 128)
    codes[n:] = exponent[:half] | (exponent[half:] << 4)
    values = words[escapes].view(np.int16)
    return payload, torch.from_numpy(escapes).pin_memory(), torch.from_numpy(values).pin_memory()


class PackedExpert:
    """Pinned source for a full-sized BF16 tensor in an offload slot."""

    def __init__(self, shape):
        self.shape = shape
        self.dtype = torch.bfloat16
        self.chunks = []
        self.payloads = [torch.empty(3 * TILE // 2, dtype=torch.uint8, pin_memory=True) for _ in range(shape.numel() // TILE)]

    def encode(self, tensor):
        if tensor.shape != self.shape or tensor.dtype != self.dtype or not tensor.is_contiguous() or tensor.numel() % TILE:
            raise ValueError("Expected a contiguous BF16 expert with a whole number of tiles")
        self.chunks = [encode_tile(x, y) for x, y in zip(tensor.view(-1).split(TILE), self.payloads, strict=True)]
        del self.payloads
        return self

    @property
    def nbytes(self):
        return sum(t.nbytes for chunk in self.chunks for t in chunk)

    def copy_to(self, target):
        from lightx2v_platform.ops.offload.cambricon_mlu import unpack_expert

        for blob, dst in zip(self.chunks, target.view(-1).split(TILE), strict=True):
            if len(blob) == 1:
                dst.copy_(blob[0], non_blocking=True)
            else:
                unpack_expert(blob, dst.view(torch.int16))


class Magi2ExpertWeight(DefaultTensor):
    """Reserve rank-local CPU storage before checkpoint reads fill the NUMA node."""

    def reserve(self, shape):
        self.storage = PackedExpert(shape)

    def _create_cpu_pin_tensor(self, tensor):
        if not hasattr(self, "storage"):
            return super()._create_cpu_pin_tensor(tensor)
        storage = self.storage
        del self.storage
        return storage.encode(tensor)

    def load_state_dict(self, destination, block_index, adapter_block_index=None):
        source = destination[resolve_block_name(self.tensor_name, block_index)]
        if isinstance(source, PackedExpert):
            source.copy_to(self.tensor_cuda_buffer)
            self.tensor = self.tensor_cuda_buffer
        else:
            self.tensor = self.tensor_cuda_buffer.copy_(source, non_blocking=True)
