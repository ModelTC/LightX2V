# SPDX-License-Identifier: Apache-2.0
"""Materialize only the offloaded EP rows and dense blocks in HIP-registered memory."""

import torch


class HygonCheckpoint:
    def __init__(self, cache, resident_block_indices, *, pin_dense):
        self.cache = cache
        self.resident_block_indices = resident_block_indices
        self.pin_dense = pin_dense

    def pack(self, index, raw):
        if index is None or index in self.resident_block_indices:
            return None
        prefix = f"blocks.{index}.mlp.moe_mlp.experts."
        packed = {}
        for key in ("w13_weight", "w2"):
            name = prefix + key
            if name not in raw or raw[name].dtype != torch.bfloat16:
                continue
            weight = raw.pop(name)
            # Write the strided gate/up pairs directly into the final mapping.
            source = weight.unflatten(1, (2, -1)).transpose(1, 2) if key == "w13_weight" else weight
            packed[name] = self.cache.materialize(source).view_as(weight)
        return packed

    def pack_host_block(self, unit):
        if self.pin_dense:
            # Use final dtypes before modality splitting. Never re-copy an expert on registration failure.
            dense = {name: tensor for name, tensor in unit.items() if ".moe_mlp.experts." not in name}
            unit.update(self.cache.materialize_dense(dense))
