"""Checkpoint loading, operator binding and weights for Qwen3/CLIP conditioning."""

import json
from pathlib import Path

import torch

from lightx2v.utils.registry_factory import EMBEDDING_WEIGHT_REGISTER
from lightx2v.utils.utils import load_safetensors_from_path

from .operators import LayerNorm, Linear, RMSNorm


def load_tensors(directory, *, device, dtype=None, variant=None):
    directory = Path(directory)
    index = sorted(directory.glob("*.safetensors.index.json"))
    if index:
        files = sorted(set(json.loads(index[0].read_text())["weight_map"].values()))
    else:
        files = sorted(directory.glob(f"*.{variant}.safetensors")) if variant else []
        files = files or sorted(p for p in directory.glob("*.safetensors") if ".fp16." not in p.name)
        if not files:
            bins = sorted(directory.glob("pytorch_model*.bin"))
            if len(bins) != 1:
                raise FileNotFoundError(f"No unambiguous local checkpoint in {directory}")
            return {k: v.to(device=device, dtype=dtype) for k, v in torch.load(bins[0], map_location="cpu", weights_only=True).items()}
    result = {}
    for file in files:
        path = directory / file if isinstance(file, str) else file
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

    def tensor(self, key):
        return self.tensors[key]

    def optional(self, key):
        return self.tensor(key) if key in self.tensors else None

    def embedding(self, name):
        if name not in self.operators:
            key = name + ".weight"
            op = EMBEDDING_WEIGHT_REGISTER["Default"](key)
            op.load({key: self.tensor(key)})
            self.operators[name] = op
        return self.operators[name]

    def linear(self, name):
        if name not in self.operators:
            self.operators[name] = Linear(self.tensor(name + ".weight"), self.optional(name + ".bias"), self.native_requires_grad)
        return self.operators[name]

    def norm(self, name, eps=1e-5):
        if name not in self.operators:
            self.operators[name] = LayerNorm(self.optional(name + ".weight"), self.optional(name + ".bias"), eps)
        return self.operators[name]

    def rms(self, name, eps=1e-6):
        if name not in self.operators:
            self.operators[name] = RMSNorm(self.tensor(name + ".weight"), eps)
        return self.operators[name]


class HYTextWeights:
    def __init__(self, qwen_path, clip_path, device):
        self.qwen_path, self.clip_path = Path(qwen_path), Path(clip_path)
        self.qwen_config = json.loads((self.qwen_path / "config.json").read_text())
        clip_config = json.loads((self.clip_path / "config.json").read_text())
        self.clip_config = clip_config.get("text_config", clip_config)
        self.qwen = TensorWeights(load_tensors(self.qwen_path, dtype=torch.bfloat16, device=device))
        self.qwen.tensors.pop("lm_head.weight", None)
        self.clip = TensorWeights(load_tensors(self.clip_path, dtype=torch.bfloat16, device=device))
        self.clip.tensors = {k: v for k, v in self.clip.tensors.items() if k.startswith("text_model.")}
