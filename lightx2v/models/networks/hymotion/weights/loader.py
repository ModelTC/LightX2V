import os
from pathlib import Path

import torch
import yaml

from .motion import HYMotionWeights
from .operators import bind_modules
from .text import HYTextWeights


class OffloadedBlocks(torch.nn.Module):
    """Keep the block states on CPU and refill one device slot per stream."""

    def __init__(self, blocks):
        super().__init__()
        for module in blocks.modules():
            if isinstance(module, torch.nn.Linear):
                module.bfloat16()
        self.states = [block.state_dict() for block in blocks]
        self.slot = blocks[0]

    def __iter__(self):
        for state in self.states:
            self.slot.load_state_dict(state)
            yield self.slot


def motion_assets_path(config):
    root = config.get("motion_assets_path") or os.getenv("HYMOTION_ASSETS_PATH") or Path(config["model_path"]) / "assets"
    return Path(root).expanduser()


def load_hymotion(config, device):
    root = Path(config["model_path"])
    checkpoint_root = root / "HY-Motion-1.0" if (root / "HY-Motion-1.0/config.yml").exists() else root
    spec = yaml.safe_load((checkpoint_root / "config.yml").read_text())
    if spec["network_module"].replace("/", ".") != "hymotion.network.hymotion_mmdit.HunyuanMotionMMDiT":
        raise ValueError("Expected a HY-Motion-1.0 MMDiT checkpoint")
    args = spec["train_pipeline_args"]
    if args.get("uncondition_mode") or not args.get("enable_ctxt_null_feat"):
        raise ValueError("HY-Motion-1.0 requires text conditioning with null context features")
    body_model = Path(config.get("body_model_path", motion_assets_path(config) / "dump_wooden")).expanduser()
    state = torch.load(checkpoint_root / "latest.ckpt", map_location="cpu", weights_only=False)["model_state_dict"]
    weights = HYMotionWeights(spec["network_module_args"], (state["mean"], state["std"]), body_model, args)
    missing, unexpected = weights.load_state_dict(state, strict=False)
    # Native checkpoint saves mean/std and all inference parameters. Reject any
    # mismatch instead of silently continuing with random initial weights.
    geometry_buffers = {"body_model.v_template", "body_model.j_template", "body_model.skin_weights", "body_model.skin_indices", "body_model.parents"}
    if set(missing) != geometry_buffers or unexpected:
        raise ValueError(f"HY-Motion checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    if config.get("cpu_offload", False):
        transformer = weights.motion_transformer
        transformer.double_blocks = OffloadedBlocks(transformer.double_blocks)
        transformer.single_blocks = OffloadedBlocks(transformer.single_blocks)
    weights = weights.eval().to(device=device, dtype=torch.float32)
    bind_modules(weights.motion_transformer)
    weights.requires_grad_(False)
    text = HYTextWeights(
        config.get("qwen_model_path", os.getenv("QWEN_MODEL_PATH", str(root / "Qwen3-8B"))),
        config.get("clip_model_path", os.getenv("CLIP_MODEL_PATH", str(root / "clip-vit-large-patch14"))),
        device=device,
    )
    return weights, text
