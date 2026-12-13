"""Startup defaults for single-device SF3D inference."""

from lightx2v.utils.set_config import merge_config


def load_config(deployment_config):
    return merge_config(
        {
            "parallel": False,
            "cpu_offload": False,
            "feature_caching": "NoCaching",
            "warmup": False,
            "attn_type": "torch_sdpa",
            "ln_norm_type": "torch",
            "conv_type": "Default",
            "dit_quant_scheme": "Default",
            "bake_resolution": 1024,
            "foreground_ratio": 0.85,
            "enable_cfg": False,
            "deterministic_algorithms": True,
            "request_defaults": {"seed": 42},
            "inference_dtype": "bf16",
        },
        deployment_config,
    )
