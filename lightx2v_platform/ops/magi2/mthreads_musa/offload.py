# SPDX-License-Identifier: Apache-2.0
"""Pageable host transfers for MAGI-2 on MUSA."""

import os
from concurrent.futures import ThreadPoolExecutor

import torch

from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager
from lightx2v_platform.ops.magi2.mthreads_musa.weights import _parallel_copy_


class MusaEventSlotManager(EventSlotWeightAsyncStreamManager):
    """Stage file-backed tensors once per slot, without changing global weight operators."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.workers = max(1, int(os.getenv("LIGHTX2V_BOUNCE_COPY_THREADS", "4")))
        self.pool = ThreadPoolExecutor(max_workers=self.workers)
        self.staging = {}
        self.pending = {}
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
        # The device-side free event protects the device slot, but cannot
        # prevent a CPU writer from overwriting an in-flight DMA source.
        buffers = self.staging.setdefault(target_buffer, {})
        ready = self.pending.get(target_buffer)
        if ready is not None:
            ready.synchronize()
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
        finally:
            if blocking:
                self.cuda_load_stream.synchronize()
            elif buffers:
                if ready is None:
                    ready = self.pending[target_buffer] = self.device_module.Event()
                ready.record(self.cuda_load_stream)

    def close(self):
        # Called after the parent has drained the load and compute streams.
        self.pool.shutdown(wait=True)
        self.pending.clear()
        self.staging.clear()


def slot_manager_class(use_contiguous: bool):
    return EventSlotWeightAsyncStreamManager if use_contiguous else MusaEventSlotManager
