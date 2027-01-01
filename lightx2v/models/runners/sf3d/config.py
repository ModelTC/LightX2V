"""Startup defaults for single-device SF3D inference."""

from lightx2v.utils.set_config import merge_config

SUPPORTED_SETTINGS = {
    "inference_dtype": "bf16",
    "feature_caching": "NoCaching",
    "attn_type": "torch_sdpa",
    "ln_norm_type": "torch",
    "conv_type": "Default",
    "dit_quant_scheme": "Default",
}

UNSUPPORTED_FEATURES = (
    "parallel",
    "seq_parallel",
    "cfg_parallel",
    "tensor_parallel",
    "cpu_offload",
    "cpu_offload_numa",
    "use_cuda_graph",
    "enable_compile",
    "use_compile",
    "dit_quantized",
    "enable_reuse",
)


def load_config(deployment_config):
    config = merge_config(
        {
            **SUPPORTED_SETTINGS,
            "parallel": False,
            "cpu_offload": False,
            "bake_resolution": 1024,
            "foreground_ratio": 0.85,
            "enable_cfg": False,
            "deterministic_algorithms": True,
            "request_defaults": {"seed": 42},
        },
        deployment_config,
    )
    unsupported = [key for key in UNSUPPORTED_FEATURES if config.get(key, False)]
    if unsupported:
        raise NotImplementedError(f"Unsupported SF3D features: {', '.join(unsupported)}")
    for key, value in SUPPORTED_SETTINGS.items():
        if config[key] != value:
            raise NotImplementedError(f"SF3D requires {key}={value!r}")
    if config["foreground_ratio"] <= 0:
        raise ValueError("foreground_ratio must be positive")
    if config["bake_resolution"] <= 0:
        raise ValueError("bake_resolution must be positive")
    return config
