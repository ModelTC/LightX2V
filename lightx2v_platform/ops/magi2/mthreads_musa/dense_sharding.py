# SPDX-License-Identifier: Apache-2.0
"""Opt-in sequence-parallel storage for resident MAGI-2 dense projections."""

from __future__ import annotations

import torch
import torch.distributed as dist

from lightx2v.models.networks.magi2.infer.offload.transformer_infer import Magi2OffloadTransformerInfer
from lightx2v.models.networks.magi2.infer.transformer_infer import Magi2TransformerInfer


def shard_dense_weights(block, rank: int, world: int) -> None:
    """Shard contiguous checkpoint rows and keep the small channel scales replicated."""
    for _, leaf in block.named_weight_leaves():
        weight = getattr(leaf, "weight", None)
        if not hasattr(leaf, "base_attrs") or weight is None or weight.ndim != 2 or weight.dtype == torch.float32:
            continue
        # A [K, N] linear can be a view of [N, K] storage. Preserve that
        # layout so scaled MM can consume the gathered matrix without a copy.
        transposed = not weight.is_contiguous() and weight.t().is_contiguous()
        storage = weight.t() if transposed else weight
        if storage.shape[0] % world:
            continue
        shard = storage.chunk(world, dim=0)[rank].clone(memory_format=torch.contiguous_format)
        leaf._dense_shard = shard
        leaf._dense_transposed = transposed
        leaf.weight = shard.t() if transposed else shard


class DenseGather:
    """Bind full weights just for the duration of a block, using one or two reusable buffers."""

    def __init__(self, blocks, device, group, *, overlap: bool):
        self.group = group
        self.plans = {}
        world = dist.get_world_size(group)
        max_bytes = 0
        for i, block in enumerate(blocks):
            entries = []
            offset = 0
            for _, leaf in block.named_weight_leaves():
                shard = getattr(leaf, "_dense_shard", None)
                if shard is None:
                    continue
                size = shard.numel() * shard.element_size() * world
                entries.append((leaf, offset, size))
                offset = (offset + size + 255) // 256 * 256
            if entries:
                self.plans[i] = entries
                max_bytes = max(max_bytes, offset)

        order = list(self.plans)
        self.overlap = overlap and len(order) > 1
        slots = 2 if self.overlap else 1
        self.slots = {index: pos % slots for pos, index in enumerate(order)}
        self.buffers = [torch.empty(max_bytes, dtype=torch.uint8, device=device) for _ in range(slots)]
        if self.overlap:
            # Reuse the SP group. A new collective during model construction can
            # strand peers if one rank fails while reading its checkpoint.
            self.backend = getattr(torch, device.type)
            self.stream = self.backend.Stream(device=device)
            self.stream.wait_stream(self.backend.current_stream(device))
            self.free = [None, None]
            self.ready = [self.backend.Event() for _ in range(slots)]
            self.next_block = dict(zip(order, order[1:]))
            self.prefetched = None

    def _gather(self, index):
        buf = self.buffers[self.slots[index]]
        for leaf, offset, size in self.plans[index]:
            src = leaf._dense_shard.view(torch.uint8).reshape(-1)
            dist.all_gather_into_tensor(buf.narrow(0, offset, size), src, group=self.group)

    def _prefetch(self, index):
        slot = self.slots[index]
        with self.backend.stream(self.stream):
            if self.free[slot] is not None:
                self.stream.wait_event(self.free[slot])
            self._gather(index)
            self.ready[slot].record(self.stream)
        self.prefetched = index

    def bind(self, index):
        slot = self.slots[index]
        buf = self.buffers[slot]
        if self.overlap:
            if self.prefetched != index:
                self._prefetch(index)
            self.backend.current_stream(buf.device).wait_event(self.ready[slot])
            self.prefetched = None
            if index in self.next_block:
                self._prefetch(self.next_block[index])
        else:
            self._gather(index)
        for leaf, offset, size in self.plans[index]:
            shard = leaf._dense_shard
            full = buf.narrow(0, offset, size).view(shard.dtype).view(-1, shard.shape[1])
            leaf.weight = full.t() if leaf._dense_transposed else full

    def release(self, index):
        for leaf, _, _ in self.plans[index]:
            shard = leaf._dense_shard
            leaf.weight = shard.t() if leaf._dense_transposed else shard
        if self.overlap:
            slot = self.slots[index]
            if self.free[slot] is None:
                self.free[slot] = self.backend.Event()
            self.free[slot].record(self.backend.current_stream(self.buffers[slot].device))

    def close(self):
        if self.overlap:
            self.stream.synchronize()
            self.overlap = False
        self.plans.clear()
        self.buffers.clear()


class _ShardedBlocks:
    def init_offload_managers(self, block_weights, device):
        super().init_offload_managers(block_weights, device)
        self.gather = DenseGather(block_weights.blocks, device, self.sp_group, overlap=self.config.get("dense_shard_async", False))

    def run_block(self, block_idx, block, *args):
        if block_idx not in self.gather.plans:
            return super().run_block(block_idx, block, *args)
        self.gather.bind(block_idx)
        try:
            return super().run_block(block_idx, block, *args)
        finally:
            self.gather.release(block_idx)

    def close(self):
        super().close()
        self.gather.close()


class ShardedMagi2TransformerInfer(_ShardedBlocks, Magi2TransformerInfer):
    pass


class ShardedMagi2OffloadTransformerInfer(_ShardedBlocks, Magi2OffloadTransformerInfer):
    pass
