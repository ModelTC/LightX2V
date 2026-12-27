"""Dispatch RMSNorm without importing optional accelerators on other platforms."""

import torch


def rms_norm(x, weight, eps):
    if torch.version.hip:
        if weight is not None:
            try:
                from aiter import rms_norm as aiter_rms_norm
            except ImportError:
                pass
            else:
                flat = x.reshape(-1, x.shape[-1]).contiguous()
                return aiter_rms_norm(flat, weight, eps).view(x.shape)
        return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)

    from lightx2v_kernel_nvidia_triton import rms_norm as triton_rms_norm

    return triton_rms_norm(x, weight, eps)
