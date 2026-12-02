import os
from pathlib import Path

import torch
import yaml

from lightx2v.models.networks.native_components.ops import bind_modules

from .motion import MotionFlowMatching
from .text import HYTextWeights


def load_hymotion(config):
    root = Path(config["model_path"])
    checkpoint_root = root / "HY-Motion-1.0" if (root / "HY-Motion-1.0/config.yml").exists() else root
    spec = yaml.safe_load((checkpoint_root / "config.yml").read_text())
    args = spec["train_pipeline_args"]
    args["network_module"] = spec["network_module"]
    args["network_module_args"] = spec["network_module_args"]
    asset_root = Path(config.get("motion_assets_path") or os.getenv("HYMOTION_ASSETS_PATH") or root / "assets").expanduser()
    stats = Path(config.get("motion_stats_path", str(asset_root / "stats"))).expanduser()
    body_model = Path(config.get("body_model_path", str(asset_root / "dump_wooden"))).expanduser()
    required = [stats / name for name in ("Mean.npy", "Std.npy")]
    required += [body_model / name for name in ("v_template.bin", "j_template.bin", "skinWeights.bin", "skinIndice.bin", "kintree.bin")]
    missing_assets = [str(path) for path in required if not path.is_file()]
    if missing_assets:
        raise FileNotFoundError("Missing HY-Motion inference inputs: " + ", ".join(missing_assets) + ". Place them under MODEL_PATH/assets or set HYMOTION_ASSETS_PATH/motion_assets_path.")
    args["mean_std_dir"] = str(stats)
    args["body_model_path"] = str(body_model)
    weights = MotionFlowMatching(**args)
    state = torch.load(checkpoint_root / "latest.ckpt", map_location="cpu", weights_only=False)["model_state_dict"]
    # Source-specific conditioning is not exposed by text-to-motion inference.
    for name in ("special_game_vtxt_feat", "special_game_ctxt_feat"):
        state.pop(name)
    missing, unexpected = weights.load_state_dict(state, strict=False)
    # Native checkpoint saves mean/std and all inference parameters. Reject any
    # mismatch instead of silently continuing with random initial weights.
    geometry_buffers = {"body_model.v_template", "body_model.j_template", "body_model.skin_weights", "body_model.skin_indices", "body_model.parents"}
    if set(missing) != geometry_buffers or unexpected:
        raise ValueError(f"HY-Motion checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    weights = weights.eval().float().cuda()
    bind_modules(weights.motion_transformer, dtype=torch.bfloat16)
    weights.requires_grad_(False)
    text = HYTextWeights(
        config.get("qwen_model_path", os.getenv("QWEN_MODEL_PATH", str(root / "Qwen3-8B"))),
        config.get("clip_model_path", os.getenv("CLIP_MODEL_PATH", str(root / "clip-vit-large-patch14"))),
        clip_text_cleanup=config.get("clip_text_cleanup", "basic"),
    )
    return weights, text
