# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel storage for resident MAGI-2 dense projections."""

from functools import partial

import torch
import torch.distributed as dist

from lightx2v.common.offload.block_layout import BlockBuffer, BlockLayout
from lightx2v.models.networks.magi2.infer.offload.transformer_infer import Magi2OffloadTransformerInfer
from lightx2v.models.networks.magi2.infer.transformer_infer import Magi2TransformerInfer

from . import get_extension


def get_dense_sharder(config, group):
    """Resolve the local shard once, before either weight loading path starts."""
    if not config.get("dense_weight_sharding") or group is None:
        return None
    world = dist.get_world_size(group)
    if world <= 1:
        return None
    if config.get("magi2_slot_graph"):
        raise ValueError("dense_weight_sharding cannot use magi2_slot_graph")
    return partial(_shard_dense_weights, rank=dist.get_rank(group), world=world)


def _shard_dense_weights(block, rank: int, world: int) -> None:
    """Shard contiguous checkpoint rows and keep channel scales replicated."""
    entries, leaves = [], {}
    for name, leaf in block.named_weight_leaves():
        weight = getattr(leaf, "weight", None)
        if not hasattr(leaf, "base_attrs") or weight is None or weight.ndim != 2 or weight.dtype == torch.float32:
            continue
        transposed = not weight.is_contiguous() and weight.t().is_contiguous()
        storage = weight.t() if transposed else weight
        if storage.shape[0] % world:
            continue
        entries.append(((name, "weight"), name, storage.shape, storage.dtype, transposed))
        leaves[name] = leaf
        shard = storage.chunk(world, dim=0)[rank].clone(memory_format=torch.contiguous_format)
        leaf.weight = shard.t() if transposed else shard
    if entries:
        block._dense_shards = BlockLayout.build(entries), leaves


class _ShardedBlocks:
    def init_offload_managers(self, block_weights, device):
        self._dense_plans = {}
        super().init_offload_managers(block_weights, device)
        blocks = {i: block._dense_shards for i, block in enumerate(block_weights.blocks) if hasattr(block, "_dense_shards")}
        if not blocks:
            return

        # Only one block is active at a time. All typed views share one allocation.
        largest = max((layout for layout, _ in blocks.values()), key=lambda layout: layout.nbytes)
        allocate_native = get_extension("offload", "allocate_dense_storage")
        storage = allocate_native(blocks, largest, device) if allocate_native else BlockBuffer.allocate(largest, device).storage
        for i, (layout, leaves) in blocks.items():
            buffer = None if allocate_native else BlockBuffer(layout, storage)
            plan = []
            for spec in layout.tensors:
                leaf = leaves[spec.name]
                shard = leaf.weight.t() if spec.transpose else leaf.weight
                if buffer is not None:
                    src = shard.view(torch.uint8).view(-1)
                    dst = buffer.storage.narrow(0, spec.offset, spec.nbytes)
                    full = buffer.view(spec, operator=True)
                else:
                    unit = storage.element_size()
                    src = shard.view(-1)
                    dst = storage.narrow(0, spec.offset // unit, spec.nbytes // unit)
                    full = dst.view(spec.shape)
                    if spec.transpose:
                        full = full.t()
                plan.append((leaf, leaf.weight, src, dst, full))
            self._dense_plans[i] = plan

    def run_block(self, block_idx, block, *args):
        plan = self._dense_plans.get(block_idx)
        if not plan:
            return super().run_block(block_idx, block, *args)
        try:
            for leaf, _, src, dst, full in plan:
                dist.all_gather_into_tensor(dst, src, group=self.sp_group)
                leaf.weight = full
            return super().run_block(block_idx, block, *args)
        finally:
            for leaf, local, *_ in plan:
                leaf.weight = local

    def close(self):
        super().close()
        self._dense_plans.clear()


class ShardedMagi2TransformerInfer(_ShardedBlocks, Magi2TransformerInfer):
    pass


class ShardedMagi2OffloadTransformerInfer(_ShardedBlocks, Magi2OffloadTransformerInfer):
    pass
