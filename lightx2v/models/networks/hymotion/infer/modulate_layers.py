# Source port; attribution and licensing: see LICENSE.txt in the model directory.
from __future__ import annotations

from torch import Tensor


def ModulateDiT_forward(self, x: Tensor) -> Tensor:
    return self.linear(self.act(x))


def modulate(x: Tensor, shift: Tensor | None = None, scale: Tensor | None = None) -> Tensor:
    if shift is not None and scale is not None:
        assert len(x.shape) == len(shift.shape) == len(scale.shape), (
            f"x, shift, scale must have the same number of dimensions, but got x.shape: {x.shape}, shift.shape: {shift.shape} and scale.shape: {scale.shape}"
        )
    if shift is not None and scale is not None:
        return x * (1 + scale) + shift
    elif shift is not None:
        return x + shift
    elif scale is not None:
        return x * (1 + scale)
    else:
        return x


def apply_gate(x: Tensor, gate: Tensor | None = None, tanh: bool = False) -> Tensor:
    if gate is not None:
        assert len(x.shape) == len(gate.shape), f"x, gate must have the same number of dimensions, but got {x.shape} and {gate.shape}"
    if gate is None:
        return x
    if tanh:
        return x * gate.tanh()
    else:
        return x * gate
