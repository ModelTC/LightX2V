import json
from pathlib import Path

import torch

from lightx2v_platform.registry_factory import PLATFORM_LAYERNORM_WEIGHT_REGISTER

from .tensors import TensorWeights, load_tensors


class SDXLWeights:
    """Load the official base-1.0 directory, without a Diffusers pipeline."""

    def __init__(self, model_path, device, unet_ops=None):
        root = Path(model_path)
        self.configs = {name: json.loads((root / name / "config.json").read_text()) for name in ("unet", "vae", "text_encoder", "text_encoder_2")}
        index = root / "model_index.json"
        self.force_zeros_for_empty_prompt = json.loads(index.read_text()).get("force_zeros_for_empty_prompt", True) if index.exists() else True
        self.scheduler_config = json.loads((root / "scheduler/scheduler_config.json").read_text())
        if self.configs["unet"]["block_out_channels"] != [320, 640, 1280]:
            raise ValueError("This adapter requires stabilityai/stable-diffusion-xl-base-1.0")
        for name in self.configs:
            dtype = torch.float32 if name == "vae" else torch.bfloat16
            tensors = load_tensors(root / name, dtype=dtype, device=device, variant="fp16")
            norm_cls = PLATFORM_LAYERNORM_WEIGHT_REGISTER.get("sdxl_unet") if name == "unet" else None
            setattr(self, name, TensorWeights(tensors, norm_cls))
        if unet_ops:
            self.packed_unet = TensorWeights(unet_ops.prepare_weights(self.unet.tensors), unet_ops.norm_cls)
