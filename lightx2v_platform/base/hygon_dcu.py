import os

import torch
import torch.distributed as dist

from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER


@PLATFORM_DEVICE_REGISTER("hygon_dcu")
class HygonDcuDevice:
    """
    Hygon DCU (AMD GPU) Device implementation for LightX2V.

    Hygon DCU uses ROCm which provides CUDA-compatible APIs through HIP.
    Most PyTorch operations work transparently through the ROCm backend.
    """

    name = "hygon_dcu"
    magi2_backend = "lightx2v_platform.ops.magi2.hygon_dcu"

    @staticmethod
    def init_device_env():
        pass

    @staticmethod
    def is_available() -> bool:
        """
        Check if Hygon DCU is available.

        Hygon DCU uses the standard CUDA API through ROCm's HIP compatibility layer.
        Returns:
            bool: True if Hygon DCU/CUDA is available
        """
        try:
            return torch.cuda.is_available()
        except ImportError:
            return False

    @staticmethod
    def get_device() -> str:
        """
        Get the device type string.

        Returns "cuda" because Hygon DCU uses CUDA-compatible APIs through ROCm.
        This allows seamless integration with existing PyTorch code.

        Returns:
            str: "cuda" for ROCm compatibility
        """
        return "cuda"

    @staticmethod
    def init_parallel_env():
        """
        Initialize distributed parallel environment for Hygon DCU.

        Uses RCCL (ROCm Collective Communications Library) which is
        compatible with NCCL APIs for multi-GPU communication.
        """
        # Bind before RCCL initializes its communicator on the current device.
        rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", "0"))
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
