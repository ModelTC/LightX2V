# SPDX-License-Identifier: Apache-2.0
"""Configuration loader and topology validator for official single-stage MAGI-2."""

from __future__ import annotations

import json
import os

from loguru import logger

from lightx2v.models.networks.magi2.output_spec import MAGI2_AUDIO_LATENT_FPS, MAGI2_FPS
from lightx2v.utils.set_config import merge_config


def _require_path(path: str, label: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"MAGI-2 missing {label} at {path}")
    return path


def configure_expert_parallelism(config: dict, seq_p_size: int, moe_num_heads: int) -> None:
    quant_keys = ("seq_p_quant_scheme", "ep_quant_scheme")
    for key in ("ep_size", "overlap_ep", "ep_chunk_size", "sp_head_chunk", *quant_keys):
        if key in config:
            raise ValueError(f"Move {key} to parallel.{key} in the MAGI-2 configuration")

    parallel = config.get("parallel")
    if not parallel:
        return

    for key in quant_keys:
        if parallel.get(key) not in (None, "fp8", "fp4"):
            raise ValueError(f"Unsupported parallel.{key}={parallel[key]!r}, expected 'fp8' or 'fp4'")

    if parallel.get("ep_chunk_size") is not None and parallel["ep_chunk_size"] < 1:
        raise ValueError("parallel.ep_chunk_size must be positive")

    ep_size = int(parallel.get("ep_size", seq_p_size))
    if ep_size < 1 or seq_p_size % ep_size != 0 or moe_num_heads % ep_size != 0:
        raise ValueError(f"parallel.ep_size ({ep_size}) must divide parallel.seq_p_size ({seq_p_size}) and moe_num_heads ({moe_num_heads})")
    parallel["ep_size"] = ep_size
    parallel.setdefault("overlap_ep", True)


def _normalize_quant_scheme(scheme: str | None) -> str | None:
    # Legacy full-range E4M3 checkpoints use the same per-channel scales.
    return "fp8-triton" if scheme == "fp8-sgl" else scheme


def load_config(deployment_config: dict) -> dict:
    import torch.distributed as dist

    from lightx2v.models.networks.magi2.checkpoint_io import resolve_magi2_arch_config
    from lightx2v_platform.base.global_var import PLATFORM

    model_path = deployment_config.get("model_path")
    if not model_path:
        raise ValueError("MAGI-2 requires model_path pointing to sand-ai/MAGI-2 (or MAGI-2-Dev)")

    config = {
        "model_cls": "magi2",
        "attn_type": "flash_attn3",
        "sage2_load_balance": True,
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
        "audio_latent_fps": MAGI2_AUDIO_LATENT_FPS,
        "time_pos_fps": 5.0,
        "request_defaults": {
            "seed": 42,
            "seconds": 10.0,
            "resolution": "720p",
            "fps": MAGI2_FPS,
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
    if PLATFORM == "musa" and config.get("single_shot_release"):
        if config["warmup"]:
            raise ValueError("single_shot_release requires warmup=false")
        # Use the same exception-safe lifecycle if the runner is reused.
        config["unload_modules"] = True
    online_mate = config.get("dit_quant_scheme") == "fp8-mate"
    if config.get("text_encoder_quant_scheme") == "fp8-mate":
        raise ValueError("fp8-mate is only supported for online DiT quantization")
    if online_mate or config["attn_type"] == "mate_fp8" or config.get("hybrid_host_offload"):
        if PLATFORM != "musa":
            raise ValueError("MAGI-2 MATE operators and hybrid_host_offload require PLATFORM=musa")
    if online_mate:
        if not config.get("dit_quantized", True):
            raise ValueError("fp8-mate requires dit_quantized=true")
        config["dit_quantized"] = True
        if config["use_compile"] and config.get("magi2_fullgraph"):
            raise ValueError("fp8-mate does not support magi2_fullgraph. Set use_compile=false for MUSA.")
    if config.get("dense_weight_sharding") and config.get("magi2_slot_graph"):
        raise ValueError("dense_weight_sharding cannot use magi2_slot_graph")
    if config.get("magi2_slot_graph"):
        if not config["use_compile"] or config.get("compile_backend", "default") != "default" or not config.get("magi2_fullgraph"):
            raise ValueError("magi2_slot_graph requires use_compile, magi2_fullgraph and the default backend")
        if not config["cpu_offload"] or config["offload_granularity"] != "block" or config.get("offload_resident_blocks") != 0:
            raise ValueError("magi2_slot_graph requires block CPU offload with offload_resident_blocks=0")
        if config.get("compile_options", {}).get("triton.cudagraphs"):
            raise ValueError("Disable Inductor CUDA graphs when capturing MAGI-2 offload slots")
        config["use_cuda_graph"] = True  # Configure NCCL graph support before group initialization.
    attention_backends = ("flash_attn3", "sage_attn2", "sage_attn2_triton", "sage_attn2_sparse", "flashinfer_nvfp4", "mate_fp8")
    if config["attn_type"] not in attention_backends:
        raise ValueError(f"MAGI-2 attn_type must be one of {attention_backends}, got {config['attn_type']!r}")

    if not isinstance(config["sage2_load_balance"], bool):
        raise ValueError("MAGI-2 sage2_load_balance must be a boolean")

    if config["attn_type"] == "sage_attn2_sparse":
        sparsity = config.get("sage2_sparsity", 0.8)
        if type(sparsity) not in (float, int) or not (sparsity == 0 or 0.5 <= sparsity <= 0.95):
            raise ValueError("MAGI-2 sage2_sparsity must be in [0.50, 0.95] or zero for a full-attention check")
        config["sage2_sparsity"] = float(sparsity)
        # Sparse block selections are local to each SP rank.
        if deployment_config.get("sage2_load_balance") and os.environ.get("RANK", "0") == "0":
            logger.warning("[magi2] sage_attn2_sparse does not support sage2_load_balance=True. Using sage2_load_balance=False.")
        config["sage2_load_balance"] = False

    if config["attn_type"] in ("sage_attn2", "sage_attn2_triton", "sage_attn2_sparse", "flashinfer_nvfp4"):
        config.setdefault("token_chunk_size", 32768)
        config.setdefault("share_moe_input_quant", True)

    # Resolve component checkpoints (official directory layout with explicit per-component overrides).
    config["base_ckpt"] = _require_path(
        config.get("base_ckpt") or os.path.join(model_path, "base"),
        "MAGI-2 base DiT checkpoint",
    )
    config["audio_latent_stats_path"] = config.get("audio_latent_stats_path") or os.path.join(config["base_ckpt"], "audio_latent_stats.safetensors")
    config["text_encoder_ckpt"] = _require_path(
        config.get("text_encoder_ckpt") or os.path.join(model_path, "text_encoder"),
        "Qwen3.5-27B text_encoder",
    )
    config["video_vae_ckpt"] = _require_path(
        config.get("video_vae_ckpt") or os.path.join(model_path, "vae", "Wan2.2_VAE.pth"),
        "Wan2.2_VAE.pth",
    )
    config["audio_vae_ckpt"] = config.get("audio_vae_ckpt") or os.path.join(model_path, "ear_vae")
    req_defaults = config["request_defaults"]
    if config.get("use_turbo_vae", True) or req_defaults.get("video_decoder", "turbo") == "turbo":
        config["use_turbo_vae"] = True
        config["turbo_vae_ckpt"] = _require_path(
            config.get("turbo_vae_ckpt") or os.path.join(model_path, "turbo_vae"),
            "turbo_vae checkpoint",
        )

    # A quantized directory must not silently load as BF16 without its scales.
    for component, path_key in (("dit", "base_ckpt"), ("text_encoder", "text_encoder_ckpt")):
        scheme_key = f"{component}_quant_scheme"
        if scheme_key in config:
            config[scheme_key] = _normalize_quant_scheme(config[scheme_key])
        index = os.path.join(config[path_key], "model.safetensors.index.json")
        if not os.path.isfile(index):
            continue
        with open(index, encoding="utf-8") as f:
            metadata = json.load(f).get("metadata", {})
        scheme = _normalize_quant_scheme(metadata.get("quant_scheme"))
        if scheme == "fp8-mate":
            raise ValueError(f"Prequantized fp8-mate is unsupported at {index}. Use the original BF16 {component} checkpoint.")
        if component == "dit" and online_mate:
            if scheme is not None:
                raise ValueError(f"fp8-mate requires a BF16 DiT checkpoint, got {scheme!r} at {index}")
            continue
        if scheme == "fp8-f16-accum":
            from lightx2v.common.checkpoint.quantized import ACTIVATION_QMAX, WEIGHT_QMAX
            from lightx2v.common.ops.mm.fp8_f16_accum import fp8_f16_accum_mm_unavailable_reason

            if (metadata.get("weight_qmax"), metadata.get("activation_qmax")) != (WEIGHT_QMAX, ACTIVATION_QMAX):
                raise ValueError(f"Expected reduced-range MAGI-2 FP8 weights at {index}")
            if reason := fp8_f16_accum_mm_unavailable_reason():
                raise RuntimeError(reason)
            config[f"{component}_fp8_activation_qmax"] = ACTIVATION_QMAX
        elif scheme not in (None, "fp8-triton"):
            raise ValueError(f"Unsupported MAGI-2 {component} quantization scheme {scheme!r}")
        configured = config.get(scheme_key)
        if configured not in (None, "Default", scheme) or config.get(f"{component}_quantized", bool(scheme)) != bool(scheme):
            raise ValueError(f"{component} quantization settings do not match {index} (scheme={scheme!r})")
        if scheme:
            config[scheme_key] = scheme
            config[f"{component}_quantized"] = True

    if PLATFORM == "musa" and config.get("dit_quant_scheme") not in (None, "Default", "fp8-mate"):
        raise ValueError("MAGI-2 on MUSA requires BF16 or online fp8-mate. Per-channel DiT scales are incompatible with MATE.")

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

    if config["attn_type"] == "sage_attn2_sparse" and seq_p_size != 8:
        raise ValueError("MAGI-2 sage_attn2_sparse requires parallel.seq_p_size=8")

    configure_expert_parallelism(config, seq_p_size, arch.moe_num_heads)
    if arch.num_attention_heads % seq_p_size != 0 or arch.num_query_groups % seq_p_size != 0:
        raise ValueError(f"MAGI-2 seq_p_size ({seq_p_size}) must divide num_attention_heads ({arch.num_attention_heads}) and num_query_groups ({arch.num_query_groups})")

    chunk = parallel.get("sp_head_chunk", 0)
    if type(chunk) is not int or chunk < 0 or (chunk and (seq_p_size != arch.num_query_groups or arch.num_attention_heads % (seq_p_size * chunk))):
        raise ValueError("parallel.sp_head_chunk needs one KV head per rank and must divide the local query head count")
    divisors = config.get("nvfp4_attn_scale_divisors")
    if divisors is not None:
        allowed = (4, 4.5, 5, 5.5, 6, 6.5, 7)
        if not isinstance(divisors, list) or not divisors or any(d not in allowed for d in divisors) or len(set(divisors)) != len(divisors):
            raise ValueError(f"nvfp4_attn_scale_divisors must be a nonempty list of unique values from {allowed}")
    if (chunk or divisors is not None) and config["attn_type"] != "flashinfer_nvfp4":
        raise ValueError("SP head pipelining and NVFP4 attention options require flashinfer_nvfp4")

    if dist.is_initialized():
        world = dist.get_world_size()
        if seq_p_size != world:
            raise ValueError(f"MAGI-2 world_size ({world}) must equal seq_p_size ({seq_p_size})")

    return config
