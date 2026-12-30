"""Startup configuration, checkpoint metadata and path validation."""

import json
import os

from loguru import logger

from lightx2v.common.request import get_input_value
from lightx2v.models.runners.registry import get_model_config_loader
from lightx2v.models.runners.request_args import get_request_default_arguments, set_input_value, validate_request_defaults
from lightx2v.utils.lockable_dict import LockableDict

CHECKPOINT_SUBFOLDERS = ("", "low_noise_model", "distill_models/low_noise_model", "original", "transformer")


def check_path_exists(path):
    """Check a configured local path, leaving remote sources to their loaders."""
    if path is None:
        return
    path = os.fspath(path)
    if path and not path.startswith(("http://", "https://", "data:")) and not os.path.exists(path):
        raise FileNotFoundError(f"File does not exist: {path}")


def validate_config_paths(config):
    """Check the DiT checkpoint selected for inference."""
    if config.get("disagg_mode") in ("encoder", "decode"):
        return
    path = config.get("dit_original_ckpt")
    # In dummy mode, dit_original_ckpt takes precedence and must point to exported metadata.
    if config.get("dit_quantized", False) and not (config.get("dummy_model", False) and path):
        path = config.get("dit_quantized_ckpt")
    check_path_exists(path)


def read_config(path):
    with open(path, "r") as f:
        return json.load(f)


def build_startup_config(config_data, *, configure_runtime=True):
    deployment_config = dict(config_data)
    config_path = deployment_config.get("config_json")
    if config_path is not None:
        logger.info(f"Loading some config from {config_path}")
        deployment_config.update(read_config(config_path))
    deployment_config["task"] = config_data.get("task")
    for name in ("model_variant", "fps"):
        if config_data.get(name) is not None:
            deployment_config[name] = config_data[name]

    if not os.path.exists(deployment_config["model_path"]):
        raise FileNotFoundError(f"Model path not found: {deployment_config['model_path']}")
    load_model_config = get_model_config_loader(deployment_config["model_cls"])
    config = load_model_config(deployment_config)
    if config.get("cpu_weight_store") is not None:
        from lightx2v.common.offload.cpu_weight_store import validate_cpu_weight_store

        validate_cpu_weight_store(config)
    if configure_runtime:
        from lightx2v.utils.parallel import configure_nccl_graph

        configure_nccl_graph(config)
    return config


def merge_config(model_config, deployment_config):
    from lightx2v.utils.image_io import validate_save_image_method

    arguments = get_request_default_arguments(model_config | deployment_config)
    defaults = validate_request_defaults(deployment_config, arguments=arguments)
    misplaced = deployment_config.keys() & arguments.keys()
    if misplaced:
        raise ValueError(f"Configure request fields under request_defaults: {', '.join(sorted(misplaced))}")
    model_config = dict(model_config)
    model_defaults = dict(model_config.pop("request_defaults", {}))
    for name in arguments:
        if name in model_config:
            model_defaults[name] = model_config.pop(name)
    config = LockableDict(model_config | deployment_config | {"request_defaults": model_defaults | defaults})
    validate_save_image_method(config.get("save_image_method", "opencv"))
    validate_nag_config(config)
    if "infer_steps" not in config and "num_inference_steps" in config:
        config["infer_steps"] = config["num_inference_steps"]
    if os.getenv("PLATFORM", "cuda") == "mps":
        assert not (config.get("lora_mode", "merge") in ("separate", "consumer") or any(config.get(key) for key in ("lora_configs", "lora_path"))), (
            "MPS inference does not support LoRA configs, dynamic LoRA, or load-time LoRA merging. "
            "Merge LoRA into the model weights offline before inference, remove the LoRA settings, and load the merged model checkpoint."
        )
    return config


def load_vae_config(deployment_config):
    path = os.path.join(deployment_config["model_path"], "vae", "config.json")
    if not os.path.exists(path):
        return {}
    vae_config = read_config(path)
    if "temperal_downsample" in vae_config:
        return {"vae_scale_factor": 2 ** len(vae_config["temperal_downsample"])}
    if "block_out_channels" in vae_config:
        return {"vae_scale_factor": 2 ** (len(vae_config["block_out_channels"]) - 1)}
    return {}


def read_checkpoint_config(model_path, subfolders=CHECKPOINT_SUBFOLDERS):
    for subfolder in subfolders:
        path = os.path.join(model_path, subfolder, "config.json")
        if os.path.exists(path):
            return read_config(path)
    return {}


def load_quantized_config(deployment_config):
    model_path = deployment_config.get("dit_quantized_ckpt")
    return {} if model_path is None else read_checkpoint_config(model_path, ("",))


def load_checkpoint_config(deployment_config):
    return read_checkpoint_config(deployment_config["model_path"]) | load_quantized_config(deployment_config) | load_vae_config(deployment_config)


def align_num_frames(num_frames: int, temporal_stride: int) -> int:
    """Align a frame count so that ``num_frames - 1`` is stride-divisible."""
    return num_frames // temporal_stride * temporal_stride + 1


def validate_nag_config(config):
    """Validate explicit overrides and leave defaults to NAG."""
    enabled = config.get("enable_nag", False)
    if not isinstance(enabled, bool):
        raise ValueError("enable_nag must be a boolean")
    if not enabled:
        return
    if config.get("warmup"):
        raise ValueError("enable_nag and warmup cannot both be true. Set warmup to false to use NAG.")

    nag = config.get("nag", {})
    if not isinstance(nag, dict):
        raise ValueError("nag must be a JSON object")
    for key in ("scale", "tau", "alpha", "sigma_end"):
        if key in nag and type(nag[key]) not in (int, float):
            raise ValueError(f"nag.{key} must be a number")
    if "scale" in nag and nag["scale"] <= 1:
        raise ValueError("nag.scale must be greater than 1")
    if "tau" in nag and nag["tau"] < 0:
        raise ValueError("nag.tau must be non-negative")
    if "alpha" in nag and not 0 < nag["alpha"] <= 1:
        raise ValueError("nag.alpha must be in (0, 1]")
    if "sigma_end" in nag and not 0 <= nag["sigma_end"] <= 1:
        raise ValueError("nag.sigma_end must be in [0, 1]")
    prompt = nag.get("negative_prompt")
    if prompt is not None and not isinstance(prompt, (str, dict)):
        raise ValueError("nag.negative_prompt must be a string, a model-specific object or null")


def normalize_num_frames(config):
    if config.get("task") not in ("i2v", "t2av", "i2av", "i2va", "s2v", "rs2v", "ltx2_s2v", "v2av"):
        return
    num_frames = get_input_value(config, "num_frames", None)
    if num_frames is None or "vae_stride" not in config:
        return
    temporal_stride = int(config["vae_stride"][0])
    if (num_frames - 1) % temporal_stride != 0:
        aligned = align_num_frames(num_frames, temporal_stride)
        set_input_value(config, "num_frames", aligned)
        logger.warning(f"`num_frames - 1` must be divisible by {temporal_stride}; using {aligned} instead of {num_frames}.")


def load_config(deployment_config):
    config = merge_config(load_checkpoint_config(deployment_config), deployment_config)
    normalize_num_frames(config)
    return config


def load_vae_only_config(deployment_config):
    return merge_config(load_vae_config(deployment_config), deployment_config)
