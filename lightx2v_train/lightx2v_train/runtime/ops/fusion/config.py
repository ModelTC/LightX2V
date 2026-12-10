"""Resolve the active device's fusion options without importing either implementation."""

from collections.abc import Mapping

from lightx2v_train.runtime.config import configured_training_fusions

SUPPORTED = {
    "mlu": {
        "qwen_image": {"complex_rope", "adaptive_layer_norm"},
        "longcat_image": {"adaptive_layer_norm"},
        "z_image": {"rms_norm"},
        "wan_t2v": {"rotary_qk", "flash_attention"},
    },
    "metax": {
        "qwen_image": {"joint_rope", "qk_rms_norm", "shared_qkv_input", "modulated_layer_norm"},
        "longcat_image": {"joint_rope", "shared_qkv_input", "modulated_layer_norm", "text_rms_norm_fp32_grad"},
        "z_image": {"qk_rope"},
        "wan_t2v": {"video_qk_rope"},
    },
}


_METAX_FULL_ONLY = {
    "qwen_image": {"trainable_scale_shift"},
    "longcat_image": {"trainable_norm_rope", "single_shared_projection_input"},
}


def resolve_features(config, backend, model):
    ops = config.get("runtime", {}).get("ops", {})
    fusion = ops.get("fusion", {})
    if not isinstance(fusion, Mapping):
        raise ValueError("runtime.ops.fusion must be a mapping keyed by backend.")
    option = f"fusion.{backend}"
    if backend in fusion:
        requested = fusion[backend]
    elif backend == "metax" and model == "wan_t2v":
        option = "fused_video_qk_rope"
        enabled = ops.get(option, False)
        if not isinstance(enabled, bool):
            raise ValueError(f"runtime.ops.{option} must be a boolean.")
        requested = ["video_qk_rope"] if enabled else []
    elif backend == "mlu":
        option = "mlu_fusions"
        requested = ops.get(option, [])
    elif model == "z_image":
        option = "z_image_fused_qk_rope"
        enabled = ops.get(option, False)
        if not isinstance(enabled, bool):
            raise ValueError(f"runtime.ops.{option} must be a boolean.")
        requested = ["qk_rope"] if enabled else []
    else:
        option = f"{model}_fusions"
        requested = configured_training_fusions(config, option, full_sft_default=model == "longcat_image")
    allowed = SUPPORTED[backend][model]
    if backend == "metax" and (config.get("training") or {}).get("train_type") == "full":
        allowed = allowed.union(_METAX_FULL_ONLY.get(model, ()))
    if not isinstance(requested, list) or any(not isinstance(name, str) or name not in allowed for name in requested):
        raise ValueError(f"runtime.ops.{option} for {backend}/{model} must be a list of names from {sorted(allowed)}.")
    return frozenset(requested)
