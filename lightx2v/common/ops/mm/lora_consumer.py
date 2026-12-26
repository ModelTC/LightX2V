"""Keep base/LoRA projections separate until their activation or residual consumer."""

from copy import copy
from typing import NamedTuple

import torch

from lightx2v.common.ops.indexed_modulation import indexed_affine
from lightx2v.common.ops.silu_mul import silu_mul


class ProjectionParts(NamedTuple):
    base: torch.Tensor
    delta: torch.Tensor | None = None

    def materialize(self):
        return self.base if self.delta is None else (self.base + self.delta).to(self.base.dtype)


def base_projection(module):
    # Share the current weight storage, not a cached pointer or a merged weight.
    # The original module remains untouched during offload and adapter switching.
    base_module = copy(module)
    base_module.has_lora_branch = False
    return base_module


def project_parts(module, hidden, base_module):
    if not module.has_lora_branch:
        return ProjectionParts(module.apply(hidden))
    return ProjectionParts(base_module.apply(hidden), module.apply_lora(hidden))


def swiglu_consumer(parts):
    if parts.delta is None:
        value, gate = parts.base.chunk(2, dim=-1)
        return silu_mul(gate, value)
    from .lora_consumer_kernels import swiglu

    return swiglu(parts.base, parts.delta)


def gated_residual_consumer(projection, residual, gate, indices):
    if isinstance(projection, ProjectionParts):
        if projection.delta is not None:
            from .lora_consumer_kernels import gated_residual

            return gated_residual(projection.base, projection.delta, residual, gate, indices)
        projection = projection.base

    return indexed_affine(projection, gate, residual, indices, modulate=False)
