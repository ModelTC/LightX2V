import asyncio
import os
import threading
import time
from contextlib import contextmanager
from functools import wraps

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


class _ProfilerState(threading.local):
    def __init__(self):
        self.no_sync = False
        self.excluded_times = []
        self.memory_stack = []


_state = _ProfilerState()


@contextmanager
def no_sync_profiling(enabled: bool = True):
    """Scope where ProfilingContext* skip cuda.synchronize on enter/exit.

    Use around AR segment loops with async VAE so nested profilers (step_pre,
    infer_main, segment end2end, AR segments total) do not insert GPU barriers
    that flatten DiT/VAE overlap. The region must end with explicit sync
    (e.g. async_vae_decoder.finish()).
    """
    if not enabled:
        yield
        return
    prev = _state.no_sync
    _state.no_sync = True
    try:
        yield
    finally:
        _state.no_sync = prev


def _record_and_reset_memory_peaks():
    # A device reset also clears the peaks of every enclosing scope.
    stack = _state.memory_stack
    if stack:
        peak_allocated = torch_device_module.max_memory_allocated()
        max_memory_reserved = getattr(torch_device_module, "max_memory_reserved", None)
        peak_reserved = max_memory_reserved() if max_memory_reserved is not None else None
        for context in stack:
            context.peak_memory_allocated = max(context.peak_memory_allocated, peak_allocated)
            if peak_reserved is not None:
                context.peak_memory_reserved = max(context.peak_memory_reserved or 0, peak_reserved)
    torch_device_module.reset_peak_memory_stats()


class _ProfilingScope:
    def _prepare_timer(self):
        self.rank_info = f"Rank {dist.get_rank()}" if dist.is_initialized() else "Single GPU"
        self._skip_sync = _state.no_sync
        if not self._skip_sync:
            torch_device_module.synchronize()

    def _elapsed(self):
        if not self._skip_sync:
            torch_device_module.synchronize()
        return time.perf_counter() - self.start_time

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return self.__exit__(exc_type, exc_val, exc_tb)

    def __call__(self, func):
        if asyncio.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                async with self:
                    return await func(*args, **kwargs)

            return async_wrapper
        else:

            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                with self:
                    return func(*args, **kwargs)

            return sync_wrapper


class _ProfilingContext(_ProfilingScope):
    prefix = ""

    def __init__(self, name, recorder_mode=0, metrics_func=None, metrics_labels=None, profile_memory=False, time_unit="seconds"):
        """
        recorder_mode = 0: disable recorder
        recorder_mode = 1: enable recorder
        recorder_mode = 2: enable recorder and force disable logger
        """
        if time_unit not in ("seconds", "ms"):
            raise ValueError(f"Unsupported time_unit: {time_unit!r}; expected 'seconds' or 'ms'.")
        self.time_unit = time_unit
        self.name = f"{self.prefix}{name}"
        self.enable_recorder = recorder_mode > 0
        self.enable_logger = recorder_mode <= 1
        self.metrics_func = metrics_func
        self.metrics_labels = metrics_labels
        self.profile_memory = profile_memory

    def _begin_memory_profile(self):
        if getattr(torch_device_module, "reset_peak_memory_stats", None) is None or getattr(torch_device_module, "max_memory_allocated", None) is None:
            return False

        try:
            _record_and_reset_memory_peaks()
        except RuntimeError:
            return False

        memory_allocated = getattr(torch_device_module, "memory_allocated", None)
        try:
            self.start_memory_allocated = memory_allocated() if memory_allocated is not None else 0
        except RuntimeError:
            self.start_memory_allocated = 0
        self.peak_memory_allocated = 0
        self.peak_memory_reserved = None
        _state.memory_stack.append(self)
        return True

    def _end_memory_profile(self):
        try:
            _record_and_reset_memory_peaks()
        except RuntimeError:
            pass
        finally:
            _state.memory_stack.remove(self)
            self._memory_profile_active = False

        peak_allocated = self.peak_memory_allocated
        peak_reserved = self.peak_memory_reserved
        start_allocated = self.start_memory_allocated
        peak_delta = max(peak_allocated - start_allocated, 0)
        gib = 1024**3
        memory_suffix = f", start_allocated {start_allocated / gib:.3f} GiB, peak_allocated {peak_allocated / gib:.3f} GiB, peak_delta {peak_delta / gib:.3f} GiB"
        if peak_reserved is not None:
            memory_suffix += f", peak_reserved {peak_reserved / gib:.3f} GiB"
        return memory_suffix

    def __enter__(self):
        self._prepare_timer()
        self._memory_profile_active = self.profile_memory and self._begin_memory_profile()
        self.start_time = time.perf_counter()
        _state.excluded_times.append(0.0)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            total_elapsed = self._elapsed()
        except RuntimeError as error:
            if exc_type is None:
                raise
            logger.warning("Profiler synchronization failed while handling {}: {}", exc_type.__name__, error)
            return False
        finally:
            excluded = _state.excluded_times.pop()
            memory_suffix = self._end_memory_profile() if self._memory_profile_active else ""
        elapsed = total_elapsed - excluded
        if self.enable_recorder and self.metrics_func:
            if self.metrics_labels:
                self.metrics_func.labels(*self.metrics_labels).observe(elapsed)
            else:
                self.metrics_func.observe(elapsed)
        if self.enable_logger:
            suffix = " (non-sync)" if self._skip_sync else ""
            display_elapsed = elapsed * 1000 if self.time_unit == "ms" else elapsed
            logger.info(f"[Profile] {self.rank_info} - {self.name} cost {display_elapsed:.6f} {self.time_unit}{memory_suffix}{suffix}")
        return False


class _NullContext(_ProfilingScope):
    # Context manager without decision branch logic overhead
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __call__(self, func):
        return func


class _ExcludedProfilingContext(_ProfilingScope):
    """用于标记应该从外层 profiling 中排除的时间段"""

    def __init__(self, name=None):
        self.name = name

    def __enter__(self):
        self._prepare_timer()
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = self._elapsed()
        stack = _state.excluded_times
        for i in range(len(stack)):
            stack[i] += elapsed
        if self.name:
            suffix = " (non-sync)" if self._skip_sync else ""
            logger.info(f"[Profile-Excluded] {self.rank_info} - {self.name} cost {elapsed:.6f} seconds (excluded from outer profiling){suffix}")
        return False


class _ProfilingContextL1(_ProfilingContext):
    prefix = "Level1_Log "


class _ProfilingContextL2(_ProfilingContext):
    prefix = "Level2_Log "


_PROFILING_DEBUG_LEVEL = int(os.getenv("PROFILING_DEBUG_LEVEL", "0"))
ProfilingContext4DebugL1 = _ProfilingContextL1 if _PROFILING_DEBUG_LEVEL >= 1 else _NullContext
ProfilingContext4DebugL2 = _ProfilingContextL2 if _PROFILING_DEBUG_LEVEL >= 2 else _NullContext
ExcludedProfilingContext = _ExcludedProfilingContext if _PROFILING_DEBUG_LEVEL >= 1 else _NullContext
