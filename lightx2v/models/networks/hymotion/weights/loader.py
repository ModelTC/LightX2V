import os
from importlib import import_module
from pathlib import Path

import torch
import yaml

from lightx2v.models.networks.native_components.ops import bind_modules

from .text import HYTextWeights


def load_object(name, args):
    name = name.replace("/", ".")
    prefix = "hymotion.network."
    if name.startswith(prefix):
        name = "lightx2v.models.networks.hymotion.weights." + name[len(prefix) :]
    if not name.startswith("lightx2v.models.networks.hymotion."):
        raise ValueError(f"Unsupported HY-Motion component: {name}")
    module, cls = name.rsplit(".", 1)
    return getattr(import_module(module), cls)(**args)


def load_hymotion(config, device):
    from .motion import HYMotionWeights

    root = Path(config["model_path"])
    checkpoint_root = root / "HY-Motion-1.0" if (root / "HY-Motion-1.0/config.yml").exists() else root
    spec = yaml.safe_load((checkpoint_root / "config.yml").read_text())
    args = spec["train_pipeline_args"]
    asset_root = Path(config.get("motion_assets_path") or os.getenv("HYMOTION_ASSETS_PATH") or root / "assets").expanduser()
    body_model = Path(config.get("body_model_path", str(asset_root / "dump_wooden"))).expanduser()
    required = [body_model / name for name in ("v_template.bin", "j_template.bin", "skinWeights.bin", "skinIndice.bin", "kintree.bin")]
    missing_assets = [str(path) for path in required if not path.is_file()]
    if missing_assets:
        raise FileNotFoundError("Missing HY-Motion inference inputs: " + ", ".join(missing_assets) + ". Place them under MODEL_PATH/assets or set HYMOTION_ASSETS_PATH/motion_assets_path.")
    state = torch.load(checkpoint_root / "latest.ckpt", map_location="cpu", weights_only=False)["model_state_dict"]
    weights = HYMotionWeights(spec["network_module"], spec["network_module_args"], (state["mean"], state["std"]), body_model, args)
    # Source-specific conditioning is not exposed by text-to-motion inference.
    for name in ("special_game_vtxt_feat", "special_game_ctxt_feat"):
        state.pop(name)
    missing, unexpected = weights.load_state_dict(state, strict=False)
    # Native checkpoint saves mean/std and all inference parameters. Reject any
    # mismatch instead of silently continuing with random initial weights.
    geometry_buffers = {"body_model.v_template", "body_model.j_template", "body_model.skin_weights", "body_model.skin_indices", "body_model.parents"}
    if set(missing) != geometry_buffers or unexpected:
        raise ValueError(f"HY-Motion checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    weights = weights.eval().to(device=device, dtype=torch.float32)
    bind_modules(weights.motion_transformer, dtype=torch.bfloat16)
    weights.requires_grad_(False)
    text = HYTextWeights(
        config.get("qwen_model_path", os.getenv("QWEN_MODEL_PATH", str(root / "Qwen3-8B"))),
        config.get("clip_model_path", os.getenv("CLIP_MODEL_PATH", str(root / "clip-vit-large-patch14"))),
        device=device,
    )
    return weights, text
