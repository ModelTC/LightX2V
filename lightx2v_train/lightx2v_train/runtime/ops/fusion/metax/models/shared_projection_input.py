"""Share one BF16 cast in the four projections of a LongCat single-stream block."""

from contextvars import ContextVar
from functools import wraps
from types import MethodType

import torch
from diffusers.models.transformers.transformer_longcat_image import LongCatImageSingleTransformerBlock

from ..shared_qkv_input import SharedInputCast

_input_cache = ContextVar("longcat_single_projection_input", default=None)


@wraps(LongCatImageSingleTransformerBlock.forward)
def _block_forward(self, *args, **kwargs):
    # Nested calls, checkpoint recomputation and exceptions each get their own lifetime.
    token = _input_cache.set({} if self.training else None)
    try:
        return LongCatImageSingleTransformerBlock.forward(self, *args, **kwargs)
    finally:
        _input_cache.reset(token)


def _linear_forward(self, input):
    cache = _input_cache.get()
    if (
        cache is not None
        and self.training
        and self.weight.requires_grad
        and input.requires_grad
        and not input.is_leaf
        and input.dtype == torch.float32
        and self.weight.dtype in (torch.float32, torch.bfloat16)
        and torch.is_autocast_enabled(input.device.type)
        and torch.get_autocast_dtype(input.device.type) == torch.bfloat16
    ):
        if cache.get("source") is not input:
            cache["source"] = input
            cache["bf16"] = input.detach().to(torch.bfloat16)
        input = SharedInputCast.apply(input, cache["bf16"])
    return torch.nn.Linear.forward(self, input)


def share_single_block_projection_input(block):
    if type(block) is not LongCatImageSingleTransformerBlock or "forward" in vars(block):
        return
    projections = (block.proj_mlp, block.attn.to_q, block.attn.to_k, block.attn.to_v)
    if any(type(layer) is not torch.nn.Linear or "forward" in vars(layer) for layer in projections):
        return
    block.forward = MethodType(_block_forward, block)
    for layer in projections:
        layer.forward = MethodType(_linear_forward, layer)
