"""One SDXL request, with an optional MLU590 kernel for the null-text CFG branch."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load_kernel():
    lib = ctypes.CDLL(str(Path(__file__).with_name("cfg.so")))
    fn = lib.cfg_merge
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ptr]
    fn.restype = ctypes.c_int
    return fn


def merge(x, positive, bias):
    # x is a fresh BF16 residual from the preceding self-attention block.
    n, c = x.shape[1:]
    if (
        x.shape[0] != 2
        or (n, c) not in ((4096, 640), (1024, 1280))
        or positive.shape != (1, n, c)
        or bias.shape != (c,)
        or x.device.type != "mlu"
        or not all(t.is_contiguous() and t.dtype == torch.bfloat16 and t.device == x.device for t in (x, positive, bias))
    ):
        raise ValueError("Expected contiguous MLU BF16 SDXL residuals with one positive image")
    status = load_kernel()(x.data_ptr(), positive.data_ptr(), bias.data_ptr(), n, c, torch.mlu.current_stream(x.device).mlu_stream)
    if status:
        raise RuntimeError(f"SDXL CFG kernel launch failed ({status})")
    return x


class RequestCache(dict):
    """K/V tensors and optional coarse features are local to one generate call."""

    def __init__(self, request, weights, steps):
        super().__init__()
        mode = os.getenv("SDXL_MLU_CFG", "tensor")
        self.bang = mode == "bang" and Path(__file__).with_name("cfg.so").is_file()
        self.zero = mode in ("tensor", "bang") and request.negative_prompt is None and request.negative_prompt_embeds is None and weights.force_zeros_for_empty_prompt
        self.step = -1
        self.coarse = None
        self.reuse = False
        self.save = False
        policy = os.getenv("SDXL_MLU_COARSE", "off")
        self.skip = ()
        if steps == 30 and request.timesteps is None and request.sigmas is None and request.denoising_end is None and self.zero:
            if policy == "six":
                self.skip = (9, 12, 15, 18, 21, 24)
            elif policy == "ten":
                self.skip = tuple(range(7, 27, 2))

    def advance(self):
        self.step += 1
        self.reuse = self.step in self.skip and self.coarse is not None
        self.save = self.step + 1 in self.skip

    def cross(self, infer, w, q, x, context, heads):
        p = q + ".attn2"
        # Without a value bias, zero text yields zero values for every head.
        # Keep the output projection bias. Explicit negatives use the original path.
        if not self.zero or p + ".to_v.bias" in w.tensors or p + ".to_out.0.bias" not in w.tensors:
            y = w.norm(q + ".norm2").apply(x)
            return x + infer.attend(w, p, y, context, heads, self)
        y = w.norm(q + ".norm2").apply(x[1:])
        positive = infer.attend(w, p, y, context[1:], heads, self)
        bias = w.tensors[p + ".to_out.0.bias"]
        if self.bang:
            return merge(x, positive, bias)
        x[:1].add_(bias)
        x[1:].add_(positive)
        return x
