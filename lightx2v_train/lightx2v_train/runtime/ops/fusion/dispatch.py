"""Install the selected backend's operators once, before distributed wrapping."""

from importlib import import_module

from loguru import logger

from lightx2v_train.runtime.attention import deterministic_training_attention_requested
from lightx2v_train.runtime.backend import get_backend

from .config import SUPPORTED, resolve_features


def apply_training_fusions(transformer, config):
    backend = {"cambricon_mlu": "mlu", "metax_cuda": "metax"}.get(get_backend().name)
    model = config["model"]["name"]
    # These models share their native trainable backbone.
    model = {
        "longcat_image_edit": "longcat_image",
        "wan22_t2v_a14b": "wan_t2v",
        "wan_t2v_14b": "wan_t2v",
    }.get(model, model)
    if backend is None or model not in SUPPORTED[backend]:
        return
    features = resolve_features(config, backend, model)
    deterministic = (
        backend == "metax" and model == "qwen_image" and (deterministic_training_attention_requested(config) or (config.get("training") or {}).get("attention_backend") == "flash_deterministic")
    )
    if not features and not deterministic:
        return
    if model == "z_image":
        adapter = import_module(f"lightx2v_train_plugin.z_image.ops.fusion.{backend}")
    else:
        adapter = import_module(f".{backend}.models.{model}", __package__)
    if deterministic:
        adapter.configure(transformer, features, deterministic=True)
    else:
        adapter.configure(transformer, features)
    logger.info("[train] fusion backend={} model={} requested={} deterministic={}", backend, model, sorted(features), deterministic)
