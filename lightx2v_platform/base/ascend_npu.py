from contextlib import contextmanager

import torch
import torch.distributed as dist

from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER


@PLATFORM_DEVICE_REGISTER("ascend_npu")
class NpuDevice:
    name = "ascend_npu"
    magi2_backend = "lightx2v_platform.ops.magi2.ascend_npu"
    block_offload_backend = "lightx2v_platform.ops.offload.ascend_npu.NpuBlockOffload"

    @staticmethod
    @contextmanager
    def native_precision():
        """Disable HF32 only for models that require full FP32 arithmetic."""
        conv, matmul = torch.npu.conv, torch.npu.matmul
        previous = conv.allow_hf32, matmul.allow_hf32
        try:
            conv.allow_hf32 = matmul.allow_hf32 = False
            yield
        finally:
            conv.allow_hf32, matmul.allow_hf32 = previous

    @staticmethod
    def init_device_env():
        import lightx2v_platform.compilation.ascend_npu  # noqa: F401

    @staticmethod
    def is_available() -> bool:
        try:
            import torch_npu

            assert torch_npu

            return torch.npu.is_available()
        except ImportError:
            return False

    @staticmethod
    def get_device() -> str:
        return "npu"

    @staticmethod
    def copy_to_cpu(destination, source, non_blocking=False):
        """Copy to CPU without losing the strides of an existing host tensor."""
        if not destination.is_contiguous():
            # NPU D2H copy_ can ignore a strided host destination's layout.
            # Complete D2H before the CPU copy, even for a non-blocking request.
            return destination.copy_(source.contiguous().to("cpu", non_blocking=False))
        return destination.copy_(source, non_blocking=non_blocking)

    @staticmethod
    def copy_transposed_weight_to_device(tensor, device, non_blocking=False):
        return tensor.t().to(device, non_blocking=non_blocking).t()

    @staticmethod
    def init_parallel_env():
        dist.init_process_group(backend="hccl")
        torch.npu.set_device(dist.get_rank())
