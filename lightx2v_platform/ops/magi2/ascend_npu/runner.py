# SPDX-License-Identifier: Apache-2.0
"""Ascend-only MAGI-2 deployment options and full-length TurboVAE warmup."""

from .mindie_fused_mhmoe import VALID_MOE_BACKENDS

attention_backends = ("rainfusion", "rainfusion_attn", "mindie_rainfusion", "rf_v3")
supports_quant_overrides = True

_RAINFUSION_DEFAULTS = {
    "pool_size": 128,
    "sparsity": 0.8,
    "precision": "bf16",
    "inner_precise": 4,
    "bsa_backend": "cann",
    "protect_first_frame": True,
    "drop_sink": False,
}


def _validate_rainfusion_setting(setting: dict | None) -> dict:
    """Validate/complete MAGI-2 RainFusion (MindIE-SD rf_v3) attention settings."""
    if setting is None:
        setting = {}
    if not isinstance(setting, dict):
        raise ValueError("MAGI-2 rainfusion_attn_setting must be a JSON object")
    unknown = sorted(set(setting) - set(_RAINFUSION_DEFAULTS))
    if unknown:
        raise ValueError(f"Unsupported rainfusion_attn_setting key(s) {unknown}; allowed: {sorted(_RAINFUSION_DEFAULTS)}")
    out = dict(_RAINFUSION_DEFAULTS)
    out.update(setting)
    if out["pool_size"] != 128:
        raise ValueError(f"rainfusion_attn_setting.pool_size supports 128 only, got {out['pool_size']!r}")
    sparsity = out["sparsity"]
    if isinstance(sparsity, bool) or not isinstance(sparsity, (int, float)) or not 0.0 <= float(sparsity) < 1.0:
        raise ValueError(f"rainfusion_attn_setting.sparsity must be a number in [0, 1), got {sparsity!r}")
    out["sparsity"] = float(sparsity)
    precision = out["precision"]
    if not isinstance(precision, str) or precision.lower() not in ("bf16", "fp16", "fp8", "mix", "mxfp4"):
        raise ValueError(
            "rainfusion_attn_setting.precision must be 'bf16', 'fp16', 'fp8' "
            "(8-bit QKV attention kernel via MindIE-SD RF-v3 BSA), 'mix' "
            "(EQBSA QMode1: per-block INT8 Q/K + per-channel FP8 V with fused "
            "learnable_sink) or 'mxfp4' (EQBSA QMode2: FP4 E2M1 Q/K/V with E8M0 "
            "scales -- the 80% sparsity is kept but the learnable_sink is NOT, "
            "so the run is rejected when the checkpoint provides attention sinks); "
            "'mxfp8' is not available in this integration, got "
            f"{precision!r}"
        )
    out["precision"] = precision.lower()
    if out["inner_precise"] != 4 or isinstance(out["inner_precise"], bool):
        raise ValueError(f"rainfusion_attn_setting.inner_precise must be 4 on Ascend A5 (rf_v3), got {out['inner_precise']!r}")
    if out["precision"] in ("mix", "mxfp4"):
        if out["bsa_backend"] != "eagle":
            raise ValueError(f"rainfusion_attn_setting.bsa_backend must be 'eagle' when precision is {out['precision']!r} (EQBSA)")
    elif out["bsa_backend"] != "cann":
        raise ValueError("rainfusion_attn_setting.bsa_backend must be 'cann' unless precision is 'mix' or 'mxfp4' (EQBSA)")
    if not isinstance(out["protect_first_frame"], bool):
        raise ValueError("rainfusion_attn_setting.protect_first_frame must be a boolean")
    if not isinstance(out["drop_sink"], bool):
        raise ValueError("rainfusion_attn_setting.drop_sink must be a boolean")
    return out


def configure(config: dict) -> None:
    if config.get("attn_type") in attention_backends:
        config["attn_type"] = "rainfusion"
        config["rainfusion_attn_setting"] = _validate_rainfusion_setting(config.get("rainfusion_attn_setting"))
        if config.get("magi2_slot_graph"):
            raise ValueError("MAGI-2 attn_type='rainfusion' does not support magi2_slot_graph")

    moe_backend = config.get("magi2_moe_backend", "native")
    if moe_backend not in VALID_MOE_BACKENDS:
        raise ValueError(f"Unsupported MAGI-2 MoE backend {moe_backend!r}")
    attn_quant_scheme = config.get("attn_quant_scheme")
    if (moe_backend != "native" or attn_quant_scheme is not None) and config.get("dit_quant_scheme") not in (None, "Default"):
        raise ValueError("MindIE MoE and attention overrides require a BF16 base checkpoint")
    if attn_quant_scheme is not None and attn_quant_scheme not in ("Default", "mxfp8-npu", "mxfp4-npu"):
        raise ValueError(
            "MAGI-2 attn_quant_scheme supports None/'Default' (BF16 QKV/O projections), "
            "'mxfp8-npu' (online W8A8 MXFP8 QKV/O projections from the BF16 checkpoint) or "
            f"'mxfp4-npu' (online W4A4 MXFP4 QKV/O projections from the BF16 checkpoint), got {attn_quant_scheme!r}"
        )
    if attn_quant_scheme in ("mxfp8-npu", "mxfp4-npu"):
        if config.get("lazy_load", False):
            raise ValueError(f"MAGI-2 attn_quant_scheme={attn_quant_scheme!r} requires lazy_load=false")
        if config.get("cpu_offload", False) and config.get("offload_granularity", "block") != "block":
            raise ValueError(f"MAGI-2 attn_quant_scheme={attn_quant_scheme!r} supports only block-granularity CPU offload (offload_granularity='block')")
    attn_offline_ckpt = config.get("magi2_attn_quant_ckpt")
    if attn_offline_ckpt is not None:
        if not isinstance(attn_offline_ckpt, str) or not attn_offline_ckpt.strip():
            raise ValueError("magi2_attn_quant_ckpt must be a non-empty directory path string or null")
        if attn_quant_scheme not in ("mxfp8-npu", "mxfp4-npu"):
            raise ValueError(f"magi2_attn_quant_ckpt (offline msModelSlim quantized attention projections) requires attn_quant_scheme in ('mxfp8-npu', 'mxfp4-npu'), got {attn_quant_scheme!r}")
        if config.get("cpu_offload_block_contiguous", False):
            raise ValueError("magi2_attn_quant_ckpt does not support cpu_offload_block_contiguous")

    if moe_backend != "native":
        if config.get("cpu_offload", False):
            if moe_backend == "mindie_fused":
                raise ValueError("mindie_fused requires resident weights (cpu_offload=false)")
            if config.get("offload_granularity", "block") != "block":
                raise ValueError(f"magi2_moe_backend={moe_backend!r} cpu_offload requires offload_granularity='block'")
        if config.get("cpu_offload_block_contiguous", False):
            raise ValueError(f"magi2_moe_backend={moe_backend!r} does not support cpu_offload_block_contiguous")

    offline_ckpt = config.get("magi2_moe_quant_ckpt")
    if offline_ckpt is not None:
        if not isinstance(offline_ckpt, str) or not offline_ckpt.strip():
            raise ValueError("magi2_moe_quant_ckpt must be a non-empty directory path string or null")
        if moe_backend not in ("mindie_fused", "mindie_fused_w8a8"):
            raise ValueError(f"magi2_moe_quant_ckpt (offline msModelSlim quantized checkpoint) is only supported with magi2_moe_backend in ('mindie_fused', 'mindie_fused_w8a8'), got {moe_backend!r}")
        config["magi2_moe_quant_ckpt"] = offline_ckpt.rstrip("/")


def _warmup_shape(self, warmup_index: int):
    from lightx2v.common.request import get_input_value
    from lightx2v.models.networks.magi2.output_spec import MAGI2_FPS

    resolution = get_input_value(self.config, "resolution", "720p")
    aspect = get_input_value(self.config, "aspect_ratio", "16:9")
    size = get_input_value(self.config, "size", [])
    fps = get_input_value(self.config, "fps", MAGI2_FPS)
    if warmup_index == 0:
        return resolution, "16:9" if aspect == "1:1" and not size else "1:1", fps, 2.0, ()

    # Exercise all eight parallel TurboVAE ranks at either frame rate.
    duration = 10.0
    if self.config.get("vae_decode_parallel", True) and get_input_value(self.config, "video_decoder", "turbo") == "turbo":
        duration *= MAGI2_FPS / fps
    seconds = max(float(get_input_value(self.config, "seconds", duration)), duration)
    return resolution, aspect, fps, seconds, size
