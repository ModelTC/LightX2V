import os

import torch
import torch.distributed as dist

from lightx2v_platform.base.nvidia import CudaDevice
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER


@PLATFORM_DEVICE_REGISTER("metax_cuda")
class MetaxDevice(CudaDevice):
    name = "cuda"

    @staticmethod
    def wrap_sdxl_unet(infer, weights):
        if os.getenv("LIGHTX2V_SDXL_METAX_OPTIMIZE") != "1" or "metax" not in torch.__version__ or "C500" not in torch.cuda.get_device_name():
            return infer
        from lightx2v_platform.ops.utils.metax_cuda.sdxl import C500UNet

        return C500UNet(infer, weights)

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
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(dist.get_rank())
