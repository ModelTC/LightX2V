"""Model-specific deployment defaults; no inference runtime is imported."""

from lightx2v.utils.set_config import merge_config


def load_config(deployment_config):
    return merge_config(
        {
            "enable_cfg": True,
            "warmup": False,
            "parallel": False,
            "cpu_offload": False,
            "feature_caching": "NoCaching",
            "attn_type": "torch_sdpa",
            "ln_norm_type": "torch",
            "conv_type": "Default",
            "dit_quant_scheme": "Default",
            "request_defaults": {"seed": 42, "num_frames": 120},
            "infer_steps": 50,
            "cfg_scale": 5.0,
            "clip_text_cleanup": "basic",
            "fps": 30,
            "inference_dtype": "bf16",
        },
        deployment_config,
    )
