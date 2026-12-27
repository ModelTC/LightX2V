# SPDX-License-Identifier: Apache-2.0
"""Configuration loader and topology validator for MAGI-2."""

from __future__ import annotations

import os

from lightx2v.models.runners.magi2.request_spec import MAGI2_COMMON
from lightx2v.utils.set_config import merge_config

MAGI2_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, "
    "static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, "
    "fused fingers, still picture, messy background, three legs, many people in the background, "
    "walking backwards, low quality, worst quality, poor quality, noise, background noise, hiss, "
    "hum, buzz, crackle, static, compression artifacts, MP3 artifacts, digital clipping, distortion, "
    "muffled, muddy, unclear, echo, reverb, room echo, over-reverberated, hollow sound, distant, "
    "washed out, harsh, shrill, piercing, grating, tinny, thin sound, boomy, bass-heavy, flat EQ, "
    "over-compressed, abrupt cut, jarring transition, sudden silence, looping artifact, music, "
    "instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, disorganized, "
    "messy, cheap sound, emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, "
    "mechanical, monotone, flat intonation, undynamic, boring, reading from a script, AI voice, "
    "synthetic, text-to-speech, TTS, insincere, fake emotion, exaggerated, overly dramatic, "
    "melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, stuttering, "
    "stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, "
    "creaky voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, "
    "plosives, p-pops, coughing, clearing throat, sneezing, speaking too fast, rushed, speaking "
    "too slow, dragged out, unnatural pauses, awkward silence, choppy, disconnected, multiple "
    "speakers, two voices, background talking, out of tune, off-key, autotune artifacts"
)


def _require_dir_or_file(path: str, label: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"MAGI-2 missing {label} at {path}")
    return path


def _load_base_config(deployment: dict) -> dict:
    root = deployment["model_path"]
    config = merge_config(
        {
            "model_cls": "magi2",
            "base_ckpt": os.path.join(root, "base"),
            "video_decoder": "turbo",
            "video_codec_options": {"crf": "17", "preset": "medium", "bf": "0"},
            "text_encoder_cpu_offload": True,
            "vae_cpu_offload": True,
            "cpu_offload": True,
            "offload_granularity": "block",
            "pin_cpu_memory": True,
            "enable_cfg": False,
            "use_compile": True,
            "warmup": True,
            "request_defaults": {"seed": 42, "size": [720, 1280]},
        },
        deployment,
    )
    if config["video_decoder"] not in ("turbo", "wan"):
        raise ValueError("MAGI-2 video_decoder must be turbo or wan")
    paths = {
        "base_ckpt": config["base_ckpt"],
        "text_encoder_ckpt": os.path.join(root, "text_encoder"),
        "video_vae_ckpt": os.path.join(root, "vae", "Wan2.2_VAE.pth"),
        "audio_vae_ckpt": os.path.join(root, "ear_vae"),
        "audio_latent_stats_path": os.path.join(config["base_ckpt"], "audio_latent_stats.safetensors"),
    }
    if config["video_decoder"] == "turbo":
        paths["turbo_vae_ckpt"] = os.path.join(root, "turbo_vae")
    for key, path in paths.items():
        config[key] = _require_dir_or_file(config.get(key) or path, key)

    parallel = config.get("parallel") or {}
    sp = parallel.get("seq_p_size", 1)
    if sp not in (1, 2, 4, 8) or parallel.get("seq_p_attn_type", "ulysses") != "ulysses" or config.get("ep_size", sp) != sp:
        raise ValueError("MAGI-2 uses the same Ulysses SP and EP group of 1, 2, 4 or 8 devices")
    if config.get("moe_backend", "torch") not in ("torch", "grouped"):
        raise ValueError("moe_backend must be torch or grouped")
    chunk = config.get("moe_chunk_size", 0)
    if type(chunk) is not int or chunk < 0:
        raise ValueError("moe_chunk_size must be a non-negative integer")
    pp = parallel.get("pp_size", 1)
    if type(pp) is not int or pp < 1:
        raise ValueError("pp_size must be a positive integer")
    if pp > 1 and config["cpu_offload"]:
        raise ValueError("MAGI-2 pipeline parallelism requires cpu_offload=false")
    if parallel.get("shard_linear") and (sp == 1 or config["cpu_offload"]):
        raise ValueError("shard_linear requires resident weights and seq_p_size > 1")
    devices = config.get("text_encoder_devices", 1)
    if type(devices) is not int or devices < 1:
        raise ValueError("text_encoder_devices must be a positive integer")
    if config.get("attention_backend", "auto") not in ("auto", "fused"):
        raise ValueError("attention_backend must be auto or fused")
    if devices > 1 and config["text_encoder_cpu_offload"]:
        raise ValueError("A distributed text encoder requires text_encoder_cpu_offload=false")
    if config["enable_cfg"] or parallel.get("cfg_p_size", 1) != 1 or parallel.get("tensor_p_size", 1) != 1:
        raise ValueError("MAGI-2 base does not use CFG or tensor parallelism")
    return config


def load_config(deployment_config: dict) -> dict:
    variant = deployment_config.get("model_variant")
    if variant not in (None, "base", "preview"):
        raise ValueError("MAGI-2 model_variant must be base or preview")
    if variant == "base" or (variant is None and os.path.isdir(os.path.join(deployment_config["model_path"], "base"))):
        return _load_base_config(deployment_config)

    from lightx2v.models.networks.magi2.arch_config import Magi2RefinerArchConfig
    from lightx2v.models.networks.magi2.loader import load_magi2_resized_meta, resolve_preview_arch_config

    model_path = deployment_config["model_path"]
    config = {
        "model_cls": "magi2",
        "load_refiner": True,
        "use_turbo_vae": True,
        "stage_offload": True,
        "vae_decode_parallel": True,
        "text_encoder_cpu_offload": True,
        "vae_cpu_offload": False,
        "text_encoder_skip_layer": 2,
        "text_encoder_max_length": 7000,
        "preview_flow_shift": 7.0,
        "refiner_flow_shift": 5.0,
        "refiner_renoise_index": 220,
        "enable_cfg": True,
        "use_compile": True,
        "warmup": True,
        "magi2_overlap_ep": True,
        "magi2_resident_budget_gb": 24.0,
        "magi2_block_resident_gb": 0.0,
        "request_defaults": {
            "seed": 42,
            "negative_prompt": MAGI2_NEGATIVE_PROMPT,
            "size": [1088, 1920],
            **{name: arg.input_info_default for name, arg in MAGI2_COMMON.items()},
        },
    }
    config = merge_config(config, deployment_config)

    # Validate component checkpoints required for the enabled stages.
    config["preview_ckpt"] = _require_dir_or_file(
        config.get("preview_ckpt") or os.path.join(model_path, "preview"),
        "preview checkpoint",
    )
    config["text_encoder_ckpt"] = _require_dir_or_file(
        config.get("text_encoder_ckpt") or os.path.join(model_path, "text_encoder"),
        "Qwen3.5 text_encoder",
    )
    config["video_vae_ckpt"] = _require_dir_or_file(
        config.get("video_vae_ckpt") or os.path.join(model_path, "vae", "Wan2.2_VAE.pth"),
        "Wan2.2_VAE.pth",
    )
    config["audio_vae_ckpt"] = _require_dir_or_file(
        config.get("audio_vae_ckpt") or os.path.join(model_path, "stable-audio-open-1.0"),
        "stable-audio-open-1.0",
    )
    if config.get("load_refiner", True):
        config["refiner_ckpt"] = _require_dir_or_file(
            config.get("refiner_ckpt") or os.path.join(model_path, "refiner"),
            "refiner checkpoint",
        )
    if config.get("use_turbo_vae", True):
        config["turbo_vae_ckpt"] = _require_dir_or_file(
            config.get("turbo_vae_ckpt") or os.path.join(model_path, "turbo_vae"),
            "turbo_vae checkpoint",
        )

    preview_arch = resolve_preview_arch_config(config["preview_ckpt"], config)
    if "audio_latent_fps" not in deployment_config:
        resized_meta = load_magi2_resized_meta(config["preview_ckpt"], config)
        eval_meta = resized_meta.get("evaluation_config") or {}
        dp_meta = eval_meta.get("data_proxy_config") or {}
        if "audio_latent_fps" in dp_meta:
            config["audio_latent_fps"] = float(dp_meta["audio_latent_fps"])

    # Validate parallel geometry before constructing process groups / models.
    parallel = config.get("parallel") or {}
    cfg_p_size = int(parallel.get("cfg_p_size", 1))
    seq_p_size = int(parallel.get("seq_p_size", 1))
    tensor_p_size = int(parallel.get("tensor_p_size", 1))
    if seq_p_size < 1 or parallel.get("seq_p_attn_type", "ulysses") != "ulysses":
        raise ValueError("MAGI-2 requires a positive seq_p_size and Ulysses attention")
    if tensor_p_size != 1:
        raise ValueError(f"MAGI-2 uses Ulysses SP + MoE EP and requires tensor_p_size=1, got {tensor_p_size}")
    if cfg_p_size not in (1, 2):
        raise ValueError(f"MAGI-2 supports cfg_p_size in (1, 2), got {cfg_p_size}")
    if cfg_p_size == 2 and not config.get("enable_cfg", True):
        raise ValueError("MAGI-2 cfg_p_size=2 requires enable_cfg=true")

    ep_size = int(config.get("ep_size", seq_p_size))
    if ep_size < 1 or seq_p_size % ep_size != 0 or preview_arch.moe_num_heads % ep_size != 0:
        raise ValueError(f"MAGI-2 ep_size ({ep_size}) must divide seq_p_size ({seq_p_size}) and moe_num_heads ({preview_arch.moe_num_heads})")
    if preview_arch.num_attention_heads % seq_p_size != 0 or preview_arch.num_query_groups % seq_p_size != 0:
        raise ValueError(f"MAGI-2 seq_p_size ({seq_p_size}) must divide num_attention_heads ({preview_arch.num_attention_heads}) and num_query_groups ({preview_arch.num_query_groups})")
    config["ep_size"] = ep_size

    if config["load_refiner"]:
        refiner = Magi2RefinerArchConfig()
        if refiner.num_attention_heads % seq_p_size or refiner.num_query_groups % seq_p_size:
            raise ValueError(f"MAGI-2 seq_p_size ({seq_p_size}) must divide Refiner attention heads ({refiner.num_attention_heads}) and query groups ({refiner.num_query_groups})")

    return config
