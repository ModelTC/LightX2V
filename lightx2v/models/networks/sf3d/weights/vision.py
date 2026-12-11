"""Named tensor storage and operator binding; contains no model forward graph."""

from .operators import Conv2d, LayerNorm, Linear


class TensorWeights:
    def __init__(self, tensors):
        self.tensors = tensors
        self.operators = {}

    def linear(self, name):
        if name not in self.operators:
            self.operators[name] = Linear(self.tensors[name + ".weight"], self.tensors.get(name + ".bias"))
        return self.operators[name]

    def conv(self, name, stride=1, padding=0):
        if name not in self.operators:
            self.operators[name] = Conv2d(self.tensors[name + ".weight"], self.tensors.get(name + ".bias"), stride, padding)
        return self.operators[name]

    def norm(self, name, eps=1e-5):
        if name not in self.operators:
            self.operators[name] = LayerNorm(self.tensors[name + ".weight"], self.tensors[name + ".bias"], eps)
        return self.operators[name]
