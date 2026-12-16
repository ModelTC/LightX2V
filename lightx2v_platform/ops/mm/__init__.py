from lightx2v_platform.base import global_var
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER


def get_fp8_gemm_triton_configs(device):
    """Return platform-specific FP8 GEMM configs or None to use the default Triton candidates."""
    platform = PLATFORM_DEVICE_REGISTER[global_var.PLATFORM]
    get_configs = getattr(platform, "fp8_gemm_triton_configs", None)
    return get_configs(device) if get_configs is not None else None
