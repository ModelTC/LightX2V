# SPDX-License-Identifier: Apache-2.0
"""Pageable host transfers for MAGI-2 on MUSA."""

import os
from concurrent.futures import ThreadPoolExecutor

import torch

from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager

from .weights import _parallel_copy_


class StagedEventSlotManager(EventSlotWeightAsyncStreamManager):
    """Stage file-backed tensors once per slot, without changing global weight operators."""

    def init_cuda_buffer(self, *args, **kwargs):
        super().init_cuda_buffer(*args, **kwargs)
        self.workers = max(1, int(os.getenv("LIGHTX2V_BOUNCE_COPY_THREADS", "4")))
        self.pool = ThreadPoolExecutor(max_workers=self.workers)
        self.staging = [{} for _ in range(self.slot_count)]
        self.can_pin = True

    def _stage(self, buffers, index, source):
        # Transposed MMWeight tensors are contiguous in checkpoint order.
        transposed = source.ndim == 2 and not source.is_contiguous() and source.t().is_contiguous()
        if transposed:
            source = source.t()
        buf = buffers.get(index)
        if buf is None or buf.shape != source.shape or buf.dtype != source.dtype:
            if not self.can_pin:
                return None
            try:
                buf = torch.empty(source.shape, dtype=source.dtype, device="cpu", pin_memory=True)
            except RuntimeError:
                self.can_pin = False
                return None
            buffers[index] = buf
        _parallel_copy_(buf, source, self.pool, self.workers)
        return buf.t() if transposed else buf

    @torch.inference_mode()
    def copy_block_to_buffer(self, target_buffer, block_idx, blocks, adapter_block_idx=None):
        if self.contiguous_transfer is not None:
            return super().copy_block_to_buffer(target_buffer, block_idx, blocks, adapter_block_idx)
        # prefetch_to_slot records readiness after this copy. Wait on the
        # host before overwriting a staging buffer still being read by DMA.
        slot = self.cuda_buffers.index(target_buffer)
        buffers = self.staging[slot]
        if buffers:
            self._ready_events[slot].synchronize()
        state = blocks[block_idx].state_dict()
        blocking = False
        for index, (key, tensor) in enumerate(state.items()):
            if tensor is None or tensor.device.type != "cpu" or tensor.is_pinned():
                continue
            staged = self._stage(buffers, index, tensor)
            if staged is None:
                blocking = True
            else:
                state[key] = staged
        try:
            target_buffer.load_state_dict(state, block_idx, adapter_block_idx)
        except BaseException:
            # A failed copy can leave work queued before the ready event is recorded.
            self.cuda_load_stream.synchronize()
            raise
        if blocking:
            self.cuda_load_stream.synchronize()

    def close(self):
        self.pool.shutdown(wait=True)
        self.staging.clear()
