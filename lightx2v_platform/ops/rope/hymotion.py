"""Shared ABI checks for the HY-Motion MLU and MetaX rotary kernels."""

import ctypes
from abc import abstractmethod
from pathlib import Path

import torch

from lightx2v_platform.base.global_var import AI_DEVICE, PLATFORM
from lightx2v_platform.ops.rope.rope_template import RopeTemplate


class NativeHYMotionRope(RopeTemplate):
    def __init__(self):
        super().__init__()
        library = Path(__file__).parent / PLATFORM / "hymotion_rope.so"
        self.kernel = getattr(ctypes.CDLL(str(library)), self.symbol)
        self.kernel.argtypes = self.argtypes
        self.kernel.restype = ctypes.c_int

    def apply(self, xq, xk, freqs):
        # The kernels read dense BF16 pairs with a fixed stride of 20 heads x 64 channels.
        if xq.shape != xk.shape or xq.shape[2:] != (20, 64) or xq.dtype != torch.bfloat16 or xk.dtype != torch.bfloat16:
            raise ValueError("HY-Motion RoPE requires matching BF16 [batch, tokens, 20, 64] inputs")
        if xq.device.type != AI_DEVICE or xq.device != xk.device or not (xq.is_contiguous() and xk.is_contiguous()):
            raise ValueError("HY-Motion RoPE requires contiguous Q/K on the selected accelerator")
        oq, ok = torch.empty_like(xq), torch.empty_like(xk)
        error = self.launch(xq, xk, freqs, oq, ok)
        if error:
            raise RuntimeError(f"HY-Motion RoPE launch on {PLATFORM} failed with code {error}")
        return oq, ok

    @abstractmethod
    def launch(self, q, k, freqs, oq, ok):
        pass
