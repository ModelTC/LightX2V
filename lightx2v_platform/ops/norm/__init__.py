import torch

from lightx2v_platform.base import global_var
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER


@torch.compiler.assume_constant_result
def get_rms_norm_triton_tile_limit(device):
    """Return the platform's element limit per RMSNorm program, which always holds at least one row, or None for the default."""
    platform = PLATFORM_DEVICE_REGISTER[global_var.PLATFORM]
    get_limit = getattr(platform, "rms_norm_triton_tile_limit", None)
    return get_limit(device) if get_limit is not None else None
