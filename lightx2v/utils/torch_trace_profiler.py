"""PyTorch profiler trace export (TensorBoard / Chrome Trace).

Wrap the target call site with TorchTraceProfileContext to collect traces.
See docs/ZH_CN/source/method_tutorials/torch_profiling.md for usage.
"""

from __future__ import annotations

import os
from typing import Callable, Literal, Optional, TypeVar

from loguru import logger

ProfileFormat = Literal["tensorboard", "chrome"]

T = TypeVar("T")


def _resolve_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.abspath(path)


def _func_label(func) -> str:
    qualname = getattr(func, "__qualname__", func.__name__)
    module = getattr(func, "__module__", "")
    return f"{module}.{qualname}" if module else qualname


class TorchTraceProfiler:
    """Track the first invoked call site across all contexts in a process."""

    _session_done = False
    _profile_owner: Optional[str] = None
    _registered_labels: set[str] = set()
    _warned_skipped: set[str] = set()

    @classmethod
    def reset_session(cls) -> None:
        cls._session_done = False
        cls._profile_owner = None
        cls._registered_labels.clear()
        cls._warned_skipped.clear()

    @classmethod
    def _register_label(cls, label: str) -> None:
        if cls._session_done or label in cls._registered_labels:
            return
        cls._registered_labels.add(label)
        if len(cls._registered_labels) > 1:
            logger.warning(f"[Profile] Multiple TorchTraceProfileContext call sites detected: {sorted(cls._registered_labels)}. Only the first invoked site will be profiled once.")

    @classmethod
    def try_claim(cls, label: str) -> bool:
        if cls._session_done:
            return False
        if cls._profile_owner is None:
            cls._profile_owner = label
            return True
        if label not in cls._warned_skipped:
            logger.warning(f"[Profile] Skip torch trace for '{label}': already profiling '{cls._profile_owner}' (one call site per process)")
            cls._warned_skipped.add(label)
        return False


class TorchTraceProfileContext:
    """The first run in a session repeats the target according to the schedule and returns its last result."""

    def __init__(
        self,
        name: Optional[str] = None,
        *,
        profile_format: ProfileFormat = "tensorboard",
        tb_dir: Optional[str] = None,
        chrome_path: Optional[str] = None,
        wait: int = 1,
        warmup: int = 3,
        active: int = 1,
        with_stack: bool = False,
        tensorboard_port: int = 16006,
    ):
        """
        Args:
            name: Optional label for logs and call-site identification. If omitted,
                the qualified name of the profiled function is used at runtime.
            profile_format: Export format, ``tensorboard`` or ``chrome``.
            tb_dir: TensorBoard logdir when ``profile_format=tensorboard``.
            chrome_path: Chrome trace output path when ``profile_format=chrome``.
            wait: Schedule wait steps (no collection).
            warmup: Schedule warmup steps (collect but do not export).
            active: Schedule active steps (export trace).
            with_stack: Whether to record Python call stacks.
            tensorboard_port: Port shown in post-profile log hints.
        """
        self.label = name
        self.profile_format = profile_format
        self.tb_dir = _resolve_path(tb_dir or "save_results/torch_profile")
        self.chrome_path = _resolve_path(chrome_path or "save_results/trace.json")
        self.wait = wait
        self.warmup = warmup
        self.active = active
        self.with_stack = with_stack
        self.tensorboard_port = tensorboard_port
        TorchTraceProfiler._register_label(name or "torch_trace")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def _export_chrome(self, prof) -> None:
        os.makedirs(os.path.dirname(self.chrome_path), exist_ok=True)
        prof.export_chrome_trace(self.chrome_path)
        logger.info(f"[Profile] step={prof.step_num} chrome={self.chrome_path}")

    def _log_done(self) -> None:
        if self.profile_format == "tensorboard":
            hints = (
                f"  TensorBoard logdir: {self.tb_dir}\n"
                f"  tensorboard --logdir {self.tb_dir} --port {self.tensorboard_port} --bind_all\n"
                f"  Open PYTORCH PROFILER: http://127.0.0.1:{self.tensorboard_port}/#pytorch_profiler\n"
                "  (Remote SSH: forward this port in your IDE and open the URL locally)"
            )
        else:
            hints = f"  Chrome trace: {self.chrome_path}\n  Open in Perfetto: https://ui.perfetto.dev/"
        logger.info(f"[Profile] torch trace export finished.\n{hints}")

    def run(self, func: Callable[..., T], /, *args, **kwargs) -> T:
        label = self.label or _func_label(func)
        if not TorchTraceProfiler.try_claim(label):
            return func(*args, **kwargs)

        steps = self.wait + self.warmup + self.active
        logger.info(
            f"[Profile] {label}: torch trace start: format={self.profile_format}, "
            f"tb_dir={self.tb_dir}, chrome={self.chrome_path}, steps={steps}, "
            f"schedule=wait{self.wait}_warmup{self.warmup}_active{self.active}, "
            f"with_stack={self.with_stack}"
        )

        from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

        if self.profile_format == "tensorboard":
            os.makedirs(self.tb_dir, exist_ok=True)
            on_trace_ready = tensorboard_trace_handler(self.tb_dir)
        else:
            on_trace_ready = self._export_chrome

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=self.wait, warmup=self.warmup, active=self.active, repeat=1),
            with_stack=self.with_stack,
            on_trace_ready=on_trace_ready,
        ) as prof:
            for _ in range(steps):
                result = func(*args, **kwargs)
                prof.step()

        TorchTraceProfiler._session_done = True
        self._log_done()
        return result
