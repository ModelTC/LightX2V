import os
from functools import lru_cache

import torch

DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "FP16": torch.float16,
    "FP32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "torch.bfloat16": torch.bfloat16,
    "torch.float16": torch.float16,
    "torch.float32": torch.float32,
}


def seed_all(seed: int) -> None:
    """Initialize inference RNGs and deterministic backend settings."""
    import random

    import numpy as np

    from lightx2v_platform.base.global_var import AI_DEVICE

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_device_module = getattr(torch, AI_DEVICE)
    torch_device_module.manual_seed(seed)
    if hasattr(torch_device_module, "manual_seed_all"):
        torch_device_module.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@lru_cache(maxsize=None)
def CHECK_PROFILING_DEBUG_LEVEL(target_level):
    current_level = int(os.getenv("PROFILING_DEBUG_LEVEL", "0"))
    return current_level >= target_level


@lru_cache(maxsize=None)
def GET_DTYPE():
    dtype = os.getenv("DTYPE", "BF16")
    assert dtype in ["BF16", "FP16", "FP32"]
    return DTYPE_MAP[dtype]


@lru_cache(maxsize=None)
def GET_LORA_DTYPE():
    dtype = os.getenv("LORA_DTYPE")
    return GET_DTYPE() if dtype is None else DTYPE_MAP[dtype]


@lru_cache(maxsize=None)
def GET_SENSITIVE_DTYPE():
    dtype = os.getenv("SENSITIVE_LAYER_DTYPE", "None")
    if dtype == "None":
        return GET_DTYPE()
    return DTYPE_MAP[dtype]


@lru_cache(maxsize=None)
def GET_RECORDER_MODE():
    return int(os.getenv("RECORDER_MODE", "0"))


@lru_cache(maxsize=None)
def GET_USE_CHANNELS_LAST_3D():
    """
    Check if channels_last_3d memory format optimization is enabled.

    When enabled (USE_CHANNELS_LAST_3D=1), Conv3d weights are converted to
    channels_last_3d format, eliminating NCHW<->NHWC format conversion overhead
    in cuDNN (~9% faster).

    Returns:
        bool: True if optimization is enabled, False otherwise (default).
    """
    return os.getenv("USE_CHANNELS_LAST_3D", "0") == "1"
