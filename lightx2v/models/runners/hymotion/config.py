"""Model-specific deployment defaults; no inference runtime is imported."""

from lightx2v.utils.set_config import merge_config

SUPPORTED_SETTINGS = {
    "inference_dtype": "bf16",
    "feature_caching": "NoCaching",
    "attn_type": "torch_sdpa",
    "ln_norm_type": "torch",
    "dit_quant_scheme": "Default",
}


UNSUPPORTED_FEATURES = ("parallel", "cfg_parallel", "seq_parallel", "tensor_parallel", "cpu_offload_numa", "use_cuda_graph", "dit_quantized", "enable_reuse")


def load_config(deployment_config):
    config = merge_config(
        {
            "enable_cfg": True,
            "parallel": False,
            "cpu_offload": False,
            **SUPPORTED_SETTINGS,
            "request_defaults": {"seed": 42, "num_frames": 120},
            "clip_text_cleanup": "basic",
        },
        deployment_config,
    )

    if config.get("hymotion_graph", False) and any(config.get(key, False) for key in ("use_compile", "cpu_offload")):
        raise ValueError("hymotion_graph requires a single device with resident weights and use_compile=false")

    unsupported = [key for key in UNSUPPORTED_FEATURES if config.get(key)]
    if unsupported:
        raise NotImplementedError(f"Unsupported HY-Motion features: {', '.join(unsupported)}")
    steps = config.get("infer_steps", 1)
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("infer_steps must be a positive integer")
    if config.get("cpu_offload") and config.get("offload_granularity", "block") != "block":
        raise ValueError("HY-Motion offloads transformer blocks")
    for key, supported in SUPPORTED_SETTINGS.items():
        if config[key] != supported:
            raise NotImplementedError(f"HY-Motion requires {key}={supported!r}")
    return config
