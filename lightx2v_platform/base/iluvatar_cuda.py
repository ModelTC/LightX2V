import os
from functools import lru_cache

import torch
import torch.distributed as dist

from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

try:
    from torch.distributed import ProcessGroupNCCL
except ImportError:
    ProcessGroupNCCL = None


# IxFormer identifies Iluvatar targets as ``ivcore11`` (BI150) and
# ``ivcore30`` (TG300).  These are backend architecture names, not NVIDIA SM
# architectures: TG300 reports (8, 1) through the CUDA compatibility layer,
# so torch.cuda.get_device_capability() must not be used to tell them apart.
ILUVATAR_ARCH_BI150 = "ivcore11"
ILUVATAR_ARCH_TG300 = "ivcore30"
_DEVICE_NAME_ARCH_HINTS = (
    (("TG-V300", "TGV300", "TG300"), ILUVATAR_ARCH_TG300),
    (("BI-V150", "BIV150", "BI150"), ILUVATAR_ARCH_BI150),
)


@lru_cache(maxsize=1)
def get_iluvatar_arch() -> str | None:
    """Return the IxFormer backend architecture name for the current GPU.

    Returns ``"ivcore11"`` for BI150 and ``"ivcore30"`` for TG300, or ``None``
    when the architecture cannot be determined.  The IxFormer-provided
    ``ixformer.cuda.cuda_arch`` is authoritative; the device-name fallback is
    only used when that attribute is unavailable.
    """
    try:
        import ixformer
    except (ImportError, OSError):
        ixformer = None

    if ixformer is not None:
        arch = getattr(getattr(ixformer, "cuda", None), "cuda_arch", None)
        if arch:
            return str(arch)

    try:
        if not torch.cuda.is_available():
            return None
        device_name = torch.cuda.get_device_name(torch.cuda.current_device())
    except (RuntimeError, AssertionError, OSError):
        return None

    upper_name = device_name.upper()
    compact_name = upper_name.replace("-", "").replace("_", "").replace(" ", "")
    for hints, arch in _DEVICE_NAME_ARCH_HINTS:
        if any(hint in upper_name or hint in compact_name for hint in hints):
            return arch
    return None


@PLATFORM_DEVICE_REGISTER("iluvatar_cuda")
class IluvatarDevice:
    name = "iluvatar_cuda"

    @staticmethod
    def get_arch() -> str | None:
        return get_iluvatar_arch()

    @staticmethod
    def init_device_env():
        pass

    @staticmethod
    def is_available() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except ImportError:
            return False

    @staticmethod
    def get_device() -> str:
        return "cuda"

    @staticmethod
    def init_parallel_env():
        if ProcessGroupNCCL is None:
            raise RuntimeError("ProcessGroupNCCL is not available. Please check your runtime environment.")
        rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", "0"))
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
        if dist.is_initialized():
            return
        pg_options = ProcessGroupNCCL.Options()
        pg_options.is_high_priority_stream = True
        dist.init_process_group(backend="nccl", pg_options=pg_options)
