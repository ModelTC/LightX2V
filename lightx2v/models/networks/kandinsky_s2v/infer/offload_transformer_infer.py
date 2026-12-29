from contextlib import suppress

import torch

from lightx2v.common.offload.manager import WeightAsyncStreamManager
from lightx2v.models.networks.kandinsky_s2v.infer.transformer_infer import KandinskyS2VTransformerInfer
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


class KandinskyS2VOffloadTransformerInfer(KandinskyS2VTransformerInfer):
    """Streams the visual blocks from pinned CPU memory through two device slots, prefetching the next block."""

    def __init__(self, config, seq_p_group=None):
        super().__init__(config, seq_p_group)
        self.offload_manager = WeightAsyncStreamManager(offload_granularity="block")

    def infer(self, weights, pre_infer_out):
        blocks = weights.blocks
        x = pre_infer_out.visual
        self.offload_manager.compute_stream.wait_stream(torch_device_module.current_stream())
        try:
            for block_idx in range(len(blocks)):
                if self.offload_manager.need_init_first_buffer:
                    self.offload_manager.init_first_buffer(blocks)
                self.offload_manager.prefetch_weights((block_idx + 1) % len(blocks), blocks)
                with torch_device_module.stream(self.offload_manager.compute_stream):
                    x = self.run_block(block_idx, self.offload_manager.cuda_buffers[0], x, pre_infer_out, block_idx in self.audio_layers)
                self.offload_manager.swap_blocks()
        except Exception:
            # A partial loop leaves slot 0 at an arbitrary block. Drain both streams and reload block 0 next time.
            with suppress(Exception):
                torch_device_module.synchronize()
            self.offload_manager.need_init_first_buffer = True
            raise
        return x

    def get_compile_block_key(self, block_idx, block):
        # Every block runs from one of the two device slots, so the graphs of a slot (one with the speech branch, one
        # without) serve all blocks.
        return id(block)
