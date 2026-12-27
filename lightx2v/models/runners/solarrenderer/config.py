"""Metadata-only startup configuration; importing this module does not load torch."""

import os

from lightx2v.models.runners.config import read_config
from lightx2v.models.runners.h3.config import VAE_CONFIG
from lightx2v.utils.set_config import merge_config


def load_config(deployment_config):
    if deployment_config.get("model_variant", "causal") != "causal":
        raise ValueError("SolarRenderer only supports model_variant='causal'")
    if deployment_config.get("task") != "v2v":
        raise ValueError("SolarRenderer requires task='v2v'")
    transformer = os.path.join(deployment_config["model_path"], "transformer_ref")
    config = read_config(os.path.join(transformer, "config.json")) | VAE_CONFIG
    config.update(
        model_variant="causal",
        dit_original_ckpt=transformer,
        infer_steps=4,
        fps=24,
        enable_cfg=False,
        use_compile=False,
        warmup=False,
        use_adaln_cache=False,
        use_condition_cache=False,
        allow_online_adaln_offload=True,
        attn_type="flash_attn3",
        rms_type="torch_native",
        rope_type="solarrenderer_rope",
        feature_caching="NoCaching",
        text_encoder_cpu_offload=True,
        vae_cpu_offload=True,
        request_defaults={"size": [768, 1344], "num_frames": 158, "seed": 0},
    )
    config = merge_config(config, deployment_config)
    if config["fps"] != 24 or config["infer_steps"] != 4:
        raise ValueError("The released SolarRenderer pairs require fps=24 and infer_steps=4")
    unsupported = (
        "enable_cfg",
        "dit_quantized",
        "lazy_load",
        "unload_modules",
        "shared_cpu_weights",
        "cpu_weight_store",
        "dit_disk_streaming",
        "enable_reuse",
        "tensor_parallel",
        "offload_resident_blocks",
        "cpu_offload_numa",
        "async_vae_decode",
        "use_fused_qkv_norm_rope",
    )
    for field in unsupported:
        if config.get(field):
            raise ValueError(f"SolarRenderer does not support {field}; use native BF16 weights and model/block offload")
    if config.get("use_kv_buffer", False) and config.get("use_compile", False):
        raise ValueError("SolarRenderer use_kv_buffer currently requires eager DiT (use_compile=false)")
    if config.get("feature_caching") != "NoCaching" or config.get("lora_mode", "merge") != "merge":
        raise ValueError("SolarRenderer requires feature_caching='NoCaching' and lora_mode='merge'")
    if config.get("attn_type") not in ("flash_attn2", "flash_attn3", "torch_sdpa"):
        raise ValueError("SolarRenderer supports flash_attn2, flash_attn3 and torch_sdpa attention")
    parallel = config.get("parallel") or {}
    if any(parallel.get(name, 1) != 1 for name in ("tensor_p_size", "cfg_p_size", "pp_size")):
        raise ValueError("SolarRenderer parallelism is Ulysses SP only")
    size = parallel.get("seq_p_size", 1)
    if isinstance(size, bool) or not isinstance(size, int) or size < 1 or config["num_attention_heads"] % size:
        raise ValueError("SolarRenderer seq_p_size must be a positive divisor of the attention head count")
    if parallel.get("seq_p_attn_type", "ulysses") != "ulysses" or parallel.get("seq_p_quant_scheme"):
        raise ValueError("SolarRenderer requires unquantized Ulysses communication")
    if config.get("use_condition_cache", False) and (size != 8 or config.get("cpu_offload", False) or config.get("use_compile", False)):
        raise ValueError("Solar condition cache requires SP8, resident DiT and use_compile=false")
    loras = config.get("lora_configs", [])
    if len(loras) != 2 or any(not item.get("path") for item in loras):
        raise ValueError("lora_configs must contain the four-step LoRA followed by the matching control LoRA")
    if not config.get("silence_latents_path"):
        raise ValueError("silence_latents_path must point to h3_silence_153_158_170.safetensors")
    return config
