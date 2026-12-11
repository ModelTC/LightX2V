"""Named tensor storage and operator binding; contains no model forward graph."""

import json
from pathlib import Path

import torch

from lightx2v.utils.registry_factory import CONV2D_WEIGHT_REGISTER, EMBEDDING_WEIGHT_REGISTER
from lightx2v.utils.utils import load_safetensors_from_path

from .operators import LayerNorm, Linear


def load_tensors(directory, *, device, dtype=None, variant=None):
    directory = Path(directory)
    index = sorted(directory.glob("*.safetensors.index.json"))
    if index:
        files = [directory / name for name in sorted(set(json.loads(index[0].read_text())["weight_map"].values()))]
    else:
        files = sorted(directory.glob(f"*.{variant}.safetensors")) if variant else []
        files = files or sorted(p for p in directory.glob("*.safetensors") if ".fp16." not in p.name)
        if not files:
            bins = sorted(directory.glob("pytorch_model*.bin"))
            if len(bins) != 1:
                raise FileNotFoundError(f"No unambiguous local checkpoint in {directory}")
            return {k: v.to(device=device, dtype=dtype) for k, v in torch.load(bins[0], map_location="cpu", weights_only=True).items()}
    result = {}
    for path in files:
        tensors = load_safetensors_from_path(str(path))
        for k, v in tensors.items():
            if k in result:
                raise ValueError(f"Duplicate checkpoint key: {k}")
            result[k] = v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
    return result


class TensorWeights:
    def __init__(self, tensors, native_requires_grad=False):
        self.tensors = tensors
        self.operators = {}
        self.native_requires_grad = native_requires_grad

    def embedding(self, name):
        if name not in self.operators:
            key = name + ".weight"
            op = EMBEDDING_WEIGHT_REGISTER["Default"](key)
            op.load({key: self.tensors[key]})
            self.operators[name] = op
        return self.operators[name]

    def linear(self, name):
        if name not in self.operators:
            self.operators[name] = Linear(self.tensors[name + ".weight"], self.tensors.get(name + ".bias"), self.native_requires_grad)
        return self.operators[name]

    def conv(self, name, stride=1, padding=0):
        if name not in self.operators:
            key = name + ".weight"
            bias = name + ".bias"
            op = CONV2D_WEIGHT_REGISTER["Default"](key, bias if bias in self.tensors else None, stride=stride, padding=padding)
            op.load(self.tensors)
            self.operators[name] = op
        return self.operators[name]

    def norm(self, name, eps=1e-5):
        if name not in self.operators:
            self.operators[name] = LayerNorm(self.tensors[name + ".weight"], self.tensors[name + ".bias"], eps)
        return self.operators[name]

    def group_norm(self, name):
        # There is no general GroupNorm registry in this base revision.
        # Weights stay separate from the model-specific group_norm call.
        if name not in self.operators:
            bias = self.tensors[name + ".bias"]
            self.operators[name] = (self.tensors[name + ".weight"].float(), None if bias is None else bias.float())
        return self.operators[name]
