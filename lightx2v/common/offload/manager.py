from concurrent.futures import ThreadPoolExecutor

import torch
from loguru import logger
from packaging.version import parse
from tqdm import tqdm

from lightx2v.utils.profiler import ExcludedProfilingContext
from lightx2v_platform.base.global_var import AI_DEVICE, PLATFORM

torch_device_module = getattr(torch, AI_DEVICE)


class WeightAsyncStreamManager(object):
    def __init__(self, offload_granularity):
        self.offload_granularity = offload_granularity
        self.init_stream = torch_device_module.Stream(priority=0)
        self.need_init_first_buffer = True
        self.lazy_load = False
        self.contiguous_group = None
        self.contiguous_transfer = None
        torch_version = parse(torch.__version__.split("+")[0])
        # Legacy name: this is the active device backend's weight-loading stream, not a CUDA-only stream.
        if PLATFORM == "cuda" and torch_version >= parse("2.7"):
            self.cuda_load_stream = torch_device_module.Stream(priority=1)
            self.compute_stream = torch_device_module.Stream(priority=1)
        elif AI_DEVICE == "xpu":
            # Intel XPU streams do not support CUDA priority levels: priority=-1
            # segfaults inside oneDNN GEMM launches and priority=1 is rejected as
            # an unrecognized stream, so use default-priority streams.
            self.cuda_load_stream = torch_device_module.Stream(priority=0)
            self.compute_stream = torch_device_module.Stream(priority=0)
        else:
            self.cuda_load_stream = torch_device_module.Stream(priority=0)
            self.compute_stream = torch_device_module.Stream(priority=-1)

    def init_cpu_buffer(self, blocks_cpu_buffer=None, phases_cpu_buffer=None):
        self.need_init_first_buffer = True
        if self.offload_granularity == "block":
            assert blocks_cpu_buffer is not None
            self.cpu_buffers = [blocks_cpu_buffer[i] for i in range(len(blocks_cpu_buffer))]
        elif self.offload_granularity == "phase":
            assert phases_cpu_buffer is not None
            self.cpu_buffers = [phases_cpu_buffer[i] for i in range(len(phases_cpu_buffer))]
        else:
            raise NotImplementedError

    def init_cuda_buffer(self, blocks_cuda_buffer=None, phases_cuda_buffer=None):
        self.need_init_first_buffer = True
        if self.offload_granularity == "block":
            assert blocks_cuda_buffer is not None
            self.cuda_buffers = [blocks_cuda_buffer[i] for i in range(len(blocks_cuda_buffer))]
        elif self.offload_granularity == "phase":
            assert phases_cuda_buffer is not None
            self.cuda_buffers = [phases_cuda_buffer[i] for i in range(len(phases_cuda_buffer))]
        else:
            raise NotImplementedError

    def init_contiguous_group(self, group):
        from lightx2v.common.offload.block_layout import ContiguousBlockTransfer

        if group is None:
            raise ValueError("No contiguous offload group was registered")
        if self.contiguous_transfer is not None:
            raise ValueError("An offload manager can initialize only one contiguous group")
        slots = list(group.device_slots)
        self.contiguous_transfer = ContiguousBlockTransfer(group.blocks, slots)
        self.contiguous_group = group
        self.cuda_buffers = slots
        logger.info(f"contiguous block offload: {len(group.blocks)} CPU buffers, {group.blocks[0].block_buffer.layout.nbytes} bytes/block, two device slots")
        self.need_init_first_buffer = True

    def _sync(self):
        """Synchronize to ensure memory visibility across streams.

        XPU streams do not guarantee cross-stream memory visibility after a
        per-stream synchronize, so we use a device-wide sync on XPU.
        On CUDA, per-stream synchronize is sufficient and preferred.
        """
        if AI_DEVICE == "xpu":
            torch_device_module.synchronize()
        else:
            self.init_stream.synchronize()

    def init_first_buffer(self, blocks, adapter_block_idx=None):
        if self.contiguous_group is not None and blocks is not self.contiguous_group.blocks:
            raise ValueError("Expected the blocks registered with this offload manager")
        with torch_device_module.stream(self.init_stream):
            if self.contiguous_transfer is not None:
                self.contiguous_transfer.copy(0, self.cuda_buffers[0])
            elif hasattr(self, "cpu_buffers"):
                if self.offload_granularity == "block":
                    self.cuda_buffers[0].load_state_dict(self.cpu_buffers[0].state_dict(), 0, adapter_block_idx)
                else:
                    self.cuda_buffers[0].load_state_dict(self.cpu_buffers[0][0].state_dict(), 0, adapter_block_idx)
            else:
                if self.offload_granularity == "block":
                    self.cuda_buffers[0].load_state_dict(blocks[0].state_dict(), 0, adapter_block_idx)
                else:
                    self.cuda_buffers[0].load_state_dict(blocks[0].compute_phases[0].state_dict(), 0, adapter_block_idx)
        self._sync()
        self.need_init_first_buffer = False

    def prefetch_weights(self, block_idx, blocks, adapter_block_idx=None):
        if self.contiguous_group is not None and blocks is not self.contiguous_group.blocks:
            raise ValueError("Expected the blocks registered with this offload manager")
        with torch_device_module.stream(self.cuda_load_stream):
            if self.contiguous_transfer is not None:
                self.contiguous_transfer.copy(block_idx, self.cuda_buffers[1])
            elif hasattr(self, "cpu_buffers"):
                self.cuda_buffers[1].load_state_dict(self.cpu_buffers[0].state_dict(), block_idx, adapter_block_idx)
            else:
                self.cuda_buffers[1].load_state_dict(blocks[block_idx].state_dict(), block_idx, adapter_block_idx)

    def prefetch_phase(self, block_idx, phase_idx, blocks, adapter_block_idx=None):
        with torch_device_module.stream(self.cuda_load_stream):
            if hasattr(self, "cpu_buffers"):
                self.cuda_buffers[phase_idx].load_state_dict(self.cpu_buffers[0][phase_idx].state_dict(), block_idx, adapter_block_idx)
            else:
                self.cuda_buffers[phase_idx].load_state_dict(blocks[block_idx].compute_phases[phase_idx].state_dict(), block_idx, adapter_block_idx)

    def swap_blocks(self):
        if AI_DEVICE == "xpu":
            torch_device_module.synchronize()
        else:
            self.cuda_load_stream.synchronize()
            self.compute_stream.synchronize()
        self.cuda_buffers[0], self.cuda_buffers[1] = (
            self.cuda_buffers[1],
            self.cuda_buffers[0],
        )

    def swap_phases(self):
        if AI_DEVICE == "xpu":
            torch_device_module.synchronize()
        else:
            self.cuda_load_stream.synchronize()
            self.compute_stream.synchronize()

    @ExcludedProfilingContext("🔥 warm_up_cpu_buffers")
    def warm_up_cpu_buffers(self, blocks_num):
        logger.info("🔥 Warming up cpu buffers...")
        for i in tqdm(range(blocks_num)):
            for phase in self.cpu_buffers[0]:
                phase.load_state_dict_from_disk(i, None)
            for phase in self.cpu_buffers[1]:
                phase.load_state_dict_from_disk(i, None)

        for phase in self.cpu_buffers[0]:
            phase.load_state_dict_from_disk(0, None)
        for phase in self.cpu_buffers[1]:
            phase.load_state_dict_from_disk(1, None)
        logger.info("✅ CPU buffers warm-up completed.")

    def init_lazy_load(self, num_workers=6):
        self.lazy_load = True
        self.executor = ThreadPoolExecutor(max_workers=num_workers)
        self.prefetch_futures = []
        self.prefetch_block_idx = -1

    def start_prefetch_block(self, block_idx, adapter_block_idx=None):
        self.prefetch_block_idx = block_idx
        self.prefetch_futures = []
        if self.offload_granularity == "block":
            future = self.executor.submit(self.cpu_buffers[1].load_state_dict_from_disk, block_idx, adapter_block_idx)
            self.prefetch_futures.append(future)
        else:
            for phase in self.cpu_buffers[1]:
                future = self.executor.submit(phase.load_state_dict_from_disk, block_idx, adapter_block_idx)
                self.prefetch_futures.append(future)

    def swap_cpu_buffers(self):
        # import time
        # wait_start = time.time()
        # already_done = all(f.done() for f in self.prefetch_futures)
        for f in self.prefetch_futures:
            f.result()
        # wait_time = time.time() - wait_start
        # logger.debug(f"[Prefetch] block {self.prefetch_block_idx}: wait={wait_time:.3f}s, already_done={already_done}")
        self.cpu_buffers = [self.cpu_buffers[1], self.cpu_buffers[0]]

    def __del__(self):
        transfer = getattr(self, "contiguous_transfer", None)
        if transfer is not None:
            try:
                self.compute_stream.synchronize()
                transfer.close()
            except RuntimeError as error:
                logger.warning("Failed to synchronize contiguous block offload during cleanup: {}", error)
        if hasattr(self, "executor") and self.executor is not None:
            for f in self.prefetch_futures:
                if not f.done():
                    f.result()
            self.executor.shutdown(wait=False)
            self.executor = None
            logger.debug("ThreadPoolExecutor shut down successfully.")
