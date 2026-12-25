import os

import torch
import torch.distributed as dist

from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER


@PLATFORM_DEVICE_REGISTER("cambricon_mlu")
class MluDevice:
    name = "mlu"
    block_offload_backend = "lightx2v_platform.ops.offload.template.TorchBlockOffload"

    @staticmethod
    def init_device_env():
        import torch_mlu  # noqa: F401

        local_rank = os.environ.get("LOCAL_RANK")
        if local_rank is not None:
            torch.mlu.set_device(int(local_rank))

    @staticmethod
    def is_available() -> bool:
        try:
            import torch_mlu

            return torch_mlu.mlu.is_available()
        except ImportError:
            return False

    @staticmethod
    def get_device() -> str:
        return "mlu"

    @staticmethod
    def init_parallel_env():
        MluDevice.init_device_env()
        dist.init_process_group(backend="cncl")

    @staticmethod
    def sdxl_unet_ops():
        if os.getenv("LIGHTX2V_SDXL_MLU_OPTIMIZE", "1") == "0" or not torch.mlu.get_device_name().startswith("MLU590"):
            return None
        from lightx2v_platform.ops.utils.cambricon_mlu.sdxl import SDXLUNetOps

        return SDXLUNetOps if SDXLUNetOps.available() else None
