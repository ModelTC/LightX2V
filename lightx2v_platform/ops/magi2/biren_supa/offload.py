# SPDX-License-Identifier: Apache-2.0
"""Keep pageable BR166M transfers on the compute stream, serialized with SCCL."""

import torch

from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager

serial_load = True


def allocate_dense_storage(blocks, largest, device):
    # SCCL needs native BF16 storage. A byte allocation reinterpreted as BF16
    # has the wrong memory layout on dual-die devices.
    dtypes = {spec.dtype for layout, _ in blocks.values() for spec in layout.tensors}
    if len(dtypes) != 1:
        raise ValueError("SCCL dense weight sharding requires a single projection dtype")
    dtype = dtypes.pop()
    return torch.empty(largest.nbytes // dtype.itemsize, dtype=dtype, device=device)


class StagedEventSlotManager(EventSlotWeightAsyncStreamManager):
    def copy_block_to_buffer(self, target_buffer, block_idx, blocks, adapter_block_idx=None):
        super().copy_block_to_buffer(target_buffer, block_idx, blocks, adapter_block_idx)
        self.cuda_load_stream.synchronize()
