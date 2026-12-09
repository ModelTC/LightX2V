"""Startup defaults for single-device SDXL inference."""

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
            "infer_steps": 30,
            "cfg_scale": 5.0,
            "enable_cfg": True,
            "request_defaults": {"seed": 42, "size": [1024, 1024]},
            "inference_dtype": "bf16",
        },
        deployment_config,
    )
