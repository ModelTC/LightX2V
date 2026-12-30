"""CUDA device capabilities shared by NVIDIA Triton kernels."""

import functools

import torch


@functools.lru_cache(None)
def get_device_info(device):
    """Return the SM version and multiprocessor count for a CUDA device."""
    p = torch.cuda.get_device_properties(device)
    return p.major * 10 + p.minor, p.multi_processor_count


def validate_fp8(device=None):
    dev = torch.cuda.current_device() if device is None else device
    sm, _ = get_device_info(dev)
    if sm < 89:
        raise RuntimeError(
            f"FP8 requires native FP8 Tensor Cores, got {torch.cuda.get_device_name(dev)} (SM{sm}). No FP8 emulation or fallback."
        )
