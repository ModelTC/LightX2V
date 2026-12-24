"""Checkpoint path discovery without importing the inference runtime."""

import os


def find_torch_model_path(config, ckpt_config_key=None, filename=None, subdir=("original", "fp8", "int8", "distill_models", "distill_fp8", "distill_int8")):
    """Use the configured path or search subdirectories in reverse order before the model root."""
    if ckpt_config_key and config.get(ckpt_config_key):
        return config[ckpt_config_key]

    if not isinstance(subdir, (list, tuple)):
        subdir = (subdir,)
    for directory in (*reversed(subdir), ""):
        path = os.path.join(config["model_path"], directory, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"PyTorch model file '{filename}' not found.\nPlease download the model from https://huggingface.co/lightx2v/ or specify the model path in the configuration file.")


def check_path_exists(path):
    """Check a configured local path, leaving remote sources to their loaders."""
    if path is None:
        return
    path = os.fspath(path)
    if path and not path.startswith(("http://", "https://", "data:")) and not os.path.exists(path):
        raise FileNotFoundError(f"File does not exist: {path}")


def validate_config_paths(config):
    """Validate checkpoint paths at inference startup."""
    check_path_exists(config.get("dit_quantized_ckpt"))
    check_path_exists(config.get("dit_original_ckpt"))

    model_cls = config.get("model_cls") or ""
    if model_cls == "ltx2_5":
        from lightx2v.models.runners.ltx2.config import validate_ltx25_paths

        validate_ltx25_paths(config)
    elif model_cls == "infinitetalk" or model_cls.startswith("wan2.2"):
        from lightx2v.models.runners.wan.config import validate_wan_paths

        validate_wan_paths(config)
