# SPDX-License-Identifier: Apache-2.0
"""Configuration loader and topology validator for official single-stage MAGI-2."""

from __future__ import annotations

import json
import os

from lightx2v.utils.set_config import merge_config


def _require_path(path: str, label: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"MAGI-2 missing {label} at {path}")
    return path


def configure_expert_parallelism(config: dict, seq_p_size: int, moe_num_heads: int) -> None:
    for key in ("ep_size", "overlap_ep"):
        if key in config:
            raise ValueError(f"Move {key} to parallel.{key} in the MAGI-2 configuration")

    parallel = config.get("parallel")
    if not parallel:
        return

    ep_size = int(parallel.get("ep_size", seq_p_size))
    if ep_size < 1 or seq_p_size % ep_size != 0 or moe_num_heads % ep_size != 0:
        raise ValueError(f"parallel.ep_size ({ep_size}) must divide parallel.seq_p_size ({seq_p_size}) and moe_num_heads ({moe_num_heads})")
    parallel["ep_size"] = ep_size
    parallel.setdefault("overlap_ep", True)


def load_config(deployment_config: dict) -> dict:
    import torch.distributed as dist

    from lightx2v.models.networks.magi2.checkpoint_io import resolve_magi2_arch_config

    model_path = deployment_config.get("model_path")
    if not model_path:
        raise ValueError("MAGI-2 requires model_path pointing to sand-ai/MAGI-2 (or MAGI-2-Dev)")

    config = {
        "model_cls": "magi2",
        "attn_type": "flash_attn3",
        "use_turbo_vae": True,
        "vae_decode_parallel": True,
        "text_encoder_cpu_offload": True,
        "vae_cpu_offload": True,
        "cpu_offload": False,
        "offload_granularity": "block",
        "cpu_offload_block_contiguous": False,
        "pre_post_resident": True,
        "first_block_resident": True,
        "pin_cpu_weights": True,
        "use_compile": True,
        "warmup": True,
        "enable_cfg": False,
        "audio_latent_fps": 43.066,
        "time_pos_fps": 5.0,
        "audio_sampling_rate": 44100,
        "request_defaults": {
            "seed": 42,
            "seconds": 10.0,
            "aspect_ratio": "16:9",
            "size": [],
            "infer_steps": 16,
            "video_shift": 7.0,
            "audio_shift": 3.0,
            "generate_audio": True,
            "video_decoder": "turbo",
            "reference_groups": [],
        },
    }
    config = merge_config(config, deployment_config)
    if config["attn_type"] not in ("flash_attn3", "sage_attn2"):
        raise ValueError(f"MAGI-2 attn_type must be 'flash_attn3' or 'sage_attn2', got {config['attn_type']!r}")

    # Resolve component checkpoints (official directory layout with explicit per-component overrides).
    config["base_ckpt"] = _require_path(
        config.get("base_ckpt") or os.path.join(model_path, "base"),
        "MAGI-2 base DiT checkpoint",
    )
    config["audio_latent_stats_path"] = _require_path(
        config.get("audio_latent_stats_path") or os.path.join(config["base_ckpt"], "audio_latent_stats.safetensors"),
        "audio_latent_stats.safetensors",
    )
    config["text_encoder_ckpt"] = _require_path(
        config.get("text_encoder_ckpt") or os.path.join(model_path, "text_encoder"),
        "Qwen3.5-27B text_encoder",
    )
    config["video_vae_ckpt"] = _require_path(
        config.get("video_vae_ckpt") or os.path.join(model_path, "vae", "Wan2.2_VAE.pth"),
        "Wan2.2_VAE.pth",
    )
    config["audio_vae_ckpt"] = _require_path(
        config.get("audio_vae_ckpt") or os.path.join(model_path, "ear_vae"),
        "εar-VAE checkpoint",
    )
    req_defaults = config["request_defaults"]
    if config.get("use_turbo_vae", True) or req_defaults.get("video_decoder", "turbo") == "turbo":
        config["use_turbo_vae"] = True
        config["turbo_vae_ckpt"] = _require_path(
            config.get("turbo_vae_ckpt") or os.path.join(model_path, "turbo_vae"),
            "turbo_vae checkpoint",
        )

    # A quantized directory must not silently load as BF16 without its scales.
    for component, path_key in (("dit", "base_ckpt"), ("text_encoder", "text_encoder_ckpt")):
        index = os.path.join(config[path_key], "model.safetensors.index.json")
        if not os.path.isfile(index):
            continue
        with open(index, encoding="utf-8") as f:
            scheme = json.load(f).get("metadata", {}).get("quant_scheme")
        if scheme not in (None, "fp8-sgl"):
            raise ValueError(f"Unsupported MAGI-2 {component} quantization scheme {scheme!r}")
        configured = config.get(f"{component}_quant_scheme")
        if configured not in (None, "Default", scheme) or config.get(f"{component}_quantized", bool(scheme)) != bool(scheme):
            raise ValueError(f"{component} quantization settings do not match {index} (scheme={scheme!r})")
        if scheme:
            config[f"{component}_quant_scheme"] = scheme
            config[f"{component}_quantized"] = True

    arch = resolve_magi2_arch_config(config["base_ckpt"], config)

    # Validate parallel topology (official MAGI-2 has no CFG; all GPUs run Ulysses SP + MoE EP).
    parallel = config.get("parallel") or {}
    cfg_p_size = int(parallel.get("cfg_p_size", 1))
    seq_p_size = int(parallel.get("seq_p_size", 1))
    tensor_p_size = int(parallel.get("tensor_p_size", 1))
    if tensor_p_size != 1:
        raise ValueError(f"MAGI-2 uses Ulysses SP + MoE EP and requires tensor_p_size=1, got {tensor_p_size}")
    if cfg_p_size != 1:
        raise ValueError(f"Official MAGI-2 does not use classifier-free guidance and requires cfg_p_size=1, got {cfg_p_size}")

    configure_expert_parallelism(config, seq_p_size, arch.moe_num_heads)
    if arch.num_attention_heads % seq_p_size != 0 or arch.num_query_groups % seq_p_size != 0:
        raise ValueError(f"MAGI-2 seq_p_size ({seq_p_size}) must divide num_attention_heads ({arch.num_attention_heads}) and num_query_groups ({arch.num_query_groups})")

    if dist.is_initialized():
        world = dist.get_world_size()
        if seq_p_size != world:
            raise ValueError(f"MAGI-2 world_size ({world}) must equal seq_p_size ({seq_p_size})")

    return config
