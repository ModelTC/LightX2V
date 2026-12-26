"""Startup defaults for single-device SDXL inference."""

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
            "infer_steps": 50,
            "cfg_scale": 5.0,
            "enable_cfg": True,
            "request_defaults": {"size": [1024, 1024]},
        },
        deployment_config,
    )
    unsupported = [key for key in UNSUPPORTED_FEATURES if config.get(key, False)]
    if unsupported:
        raise NotImplementedError(f"Unsupported SDXL features: {', '.join(unsupported)}")
    for key, value in SUPPORTED_SETTINGS.items():
        if config[key] != value:
            raise NotImplementedError(f"SDXL requires {key}={value!r}")
    if not isinstance(config["infer_steps"], int) or config["infer_steps"] < 1:
        raise ValueError("infer_steps must be a positive integer")
    return config
