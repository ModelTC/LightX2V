# SPDX-License-Identifier: Apache-2.0
"""Keep pageable BR166M transfers on the compute stream, serialized with SCCL."""

from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager

serial_load = True


class StagedEventSlotManager(EventSlotWeightAsyncStreamManager):
    def copy_block_to_buffer(self, target_buffer, block_idx, blocks, adapter_block_idx=None):
        super().copy_block_to_buffer(target_buffer, block_idx, blocks, adapter_block_idx)
        self.cuda_load_stream.synchronize()
