"""Resolve the official MAGI-2 checkpoint layout or a split installation."""

import os
from pathlib import Path

from lightx2v.models.runners.request_args import get_request_default_arguments, validate_request_defaults
from lightx2v.utils.lockable_dict import LockableDict


def load_config(deployment_config):
    root = Path(deployment_config["model_path"]).expanduser().resolve()
    sibling = Path(__file__).resolve().parents[5] / "MAGI-2-main"
    config = LockableDict(
        {
            "native_root": os.environ.get("MAGI2_NATIVE_ROOT", str(sibling)),
            "dit_original_ckpt": str(root / "base"),
            "text_encoder_ckpt": str(root / "text_encoder"),
            "audio_vae_ckpt": str(root / "ear_vae"),
            "turbo_vae_ckpt": str(root / "turbo_vae"),
            "dit_device": "mlu",
            "text_device": "cpu",
            "decode_device": "cpu",
            "resident_gib": 32,
            "request_defaults": {"seed": 42, "size": [720, 1280], "seconds": 1.0, "infer_steps": 16},
        }
    )
    # No image inputs: validate request fields without importing optional HEIF codecs.
    args = get_request_default_arguments(deployment_config)
    misplaced = deployment_config.keys() & args.keys()
    if misplaced:
        raise ValueError(f"Move {sorted(misplaced)} under request_defaults")
    defaults = validate_request_defaults(deployment_config, arguments=args)
    initial = config["request_defaults"]
    config.update(deployment_config)
    config["request_defaults"] = initial | defaults
    for key in ("native_root", "dit_original_ckpt", "text_encoder_ckpt", "audio_vae_ckpt", "turbo_vae_ckpt"):
        path = Path(os.path.expandvars(config[key])).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"{key}: {path}")
        config[key] = str(path)
    for key in ("dit_device", "text_device", "decode_device"):
        if config[key] not in ("mlu", "cpu"):
            raise ValueError(f"{key} must be mlu or cpu")
    if config.get("parallel"):
        raise ValueError("Use torchrun --nproc_per_node for MAGI-2 base. EP and Ulysses both use the world group.")
    if float(config["resident_gib"]) < 0:
        raise ValueError("resident_gib cannot be negative")
    return config
