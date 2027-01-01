"""Choose the SF3D operations once per model, without loading other device SDKs."""

from lightx2v_platform.base.global_var import PLATFORM

from .base import SF3DOps


def create_ops(device, config):
    if PLATFORM == "cambricon_mlu":
        from .cambricon_mlu import MLUOps

        return MLUOps(device)
    if PLATFORM == "ascend_npu":
        from .ascend_npu import AscendOps

        return AscendOps()
    if PLATFORM == "metax_cuda":
        from .metax_cuda import MetaXOps

        return MetaXOps(device, config)
    return SF3DOps()
