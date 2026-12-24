"""Checkpoint loading, operator binding and weights for Qwen3/CLIP conditioning."""

import json
from pathlib import Path

import torch

from lightx2v.utils.registry_factory import EMBEDDING_WEIGHT_REGISTER
from lightx2v.utils.utils import load_safetensors_from_path

from .operators import Linear, Norm


def load_tensors(directory, *, device, dtype=None):
    directory = Path(directory)
    index = sorted(directory.glob("*.safetensors.index.json"))
    if index:
        files = [directory / name for name in sorted(set(json.loads(index[0].read_text())["weight_map"].values()))]
    else:
        files = sorted(p for p in directory.glob("*.safetensors") if ".fp16." not in p.name)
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


def bind_text_operators(tensors, embedding_name, eps, *, rms):
    """Bind the token embedding, projection matrices and normalization vectors once."""
    key = embedding_name + ".weight"
    embedding = EMBEDDING_WEIGHT_REGISTER["Default"](key)
    embedding.load({key: tensors.pop(key)})
    operators = {embedding_name: embedding}
    for name, weight in tensors.items():
        if not name.endswith(".weight"):
            continue
        layer = name.removesuffix(".weight")
        bias = tensors.get(layer + ".bias")
        operators[layer] = Linear(weight, bias) if weight.ndim == 2 else Norm(weight, bias, eps, rms=rms)
    return operators


class HYTextWeights:
    def __init__(self, qwen_path, clip_path, device):
        self.qwen_path, self.clip_path = Path(qwen_path), Path(clip_path)
        self.qwen_config = json.loads((self.qwen_path / "config.json").read_text())
        clip_config = json.loads((self.clip_path / "config.json").read_text())
        self.clip_config = clip_config.get("text_config", clip_config)
        qwen = load_tensors(self.qwen_path, dtype=torch.bfloat16, device=device)
        qwen.pop("lm_head.weight", None)
        self.qwen = bind_text_operators(qwen, "model.embed_tokens", self.qwen_config["rms_norm_eps"], rms=True)
        clip = load_tensors(self.clip_path, dtype=torch.bfloat16, device=device)
        clip = {k: v for k, v in clip.items() if k.startswith("text_model.")}
        self.clip_positions = clip.pop("text_model.embeddings.position_embedding.weight")
        self.clip = bind_text_operators(clip, "text_model.embeddings.token_embedding", self.clip_config["layer_norm_eps"], rms=False)
