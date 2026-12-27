"""Bind device-specific SDXL operators once per model."""

import zlib
from contextlib import nullcontext
from functools import partial

from lightx2v_platform.base.global_var import PLATFORM


class UNetState:
    """One denoising request. Text projections are constant across Euler steps."""

    def __init__(self, *, cache=False, zero_cfg=False, reuse_steps=()):
        self.kv = {} if cache else None
        self.zero_cfg = zero_cfg
        self.reuse_steps = reuse_steps
        self.coarse = None

    def project_geglu(self, weights, block, x, activation):
        return activation(weights.linear(block + ".ff.net.0.proj")(x))

    def cross_residual(self, infer, weights, block, x, context, heads):
        name = block + ".attn2"
        norm = weights.norm(block + ".norm2")
        query = getattr(norm, "apply_cfg_positive", norm.apply)(x[1:])
        positive = infer.attend(weights, name, query, context[1:], heads, self.kv)
        # V(0) is zero, so the negative branch contributes only the output bias.
        bias = weights.tensors.get(name + ".to_out.0.bias")
        if bias is not None:
            return self.merge(x, positive, bias)
        x[1:].add_(positive)
        return x

    @staticmethod
    def merge(x, positive, bias):
        x[:1].add_(bias)
        x[1:].add_(positive)
        return x


class SDXLOps:
    precision = nullcontext
    fast_png = False

    def bind(self, infer_cls, config, weights):
        return partial(infer_cls(config).infer, weights)

    def request_state(self, request, weights, steps, do_cfg, context):
        return UNetState()

    def save_image(self, picture, path):
        if self.fast_png and path.suffix.lower() == ".png":
            picture.save(path, compress_level=1, compress_type=zlib.Z_RLE)
        else:
            picture.save(path)


def create_ops():
    if PLATFORM == "ascend_npu":
        from .ascend_npu import AscendOps

        return AscendOps()
    if PLATFORM == "cambricon_mlu":
        from .cambricon_mlu import MLUOps

        if MLUOps.available():
            return MLUOps()
    if PLATFORM == "metax_cuda":
        from .metax_cuda import MetaXOps

        if MetaXOps.available():
            return MetaXOps()
    return SDXLOps()
