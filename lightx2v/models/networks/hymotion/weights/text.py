"""Checkpoint tensors and model metadata for Qwen3/CLIP conditioning."""

import json
from pathlib import Path

import torch

from lightx2v.models.networks.native_components.checkpoint import TensorWeights, load_tensors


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
