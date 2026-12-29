import torch

from lightx2v.utils.registry_factory import MM_WEIGHT_REGISTER

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_PER_CHANNEL_FP8_SCHEMES = (
    "fp8-triton",
    "fp8-torchao",
    "fp8-q8f",
    "fp8-f16-accum",
    "fp8-f32-accum",
    "fp8-rocm",
    "fp8-musa",
)
_DIFFUSION_MODEL_PREFIX = "model.diffusion_model."


def _is_qwen_linear_weight(key, tensor):
    return tensor.ndim == 2 and key.endswith(".weight") and not key.endswith("addition_t_embedding.weight")


def resolve_qwen_mm_type(weight_name, mm_type, config, weight_dict=None):
    if mm_type == "Default" or config.get("weight_auto_quant", False) or weight_dict is None:
        return mm_type
    weight = weight_dict.get(weight_name)
    if weight is None:
        return mm_type
    if weight.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return "Default"
    return mm_type


def create_qwen_mm_weight(weight_name, bias_name, mm_type, config, weight_dict=None, *args, **kwargs):
    resolved_mm_type = resolve_qwen_mm_type(weight_name, mm_type, config, weight_dict)
    weight_module = MM_WEIGHT_REGISTER[resolved_mm_type](weight_name, bias_name, *args, **kwargs)
    weight_module.set_config(config)
    return weight_module


def normalize_qwen_checkpoint_weights(
    weight_dict,
    config,
    *,
    quantized,
    infer_dtype,
    sensitive_dtype,
    sensitive_layer=(),
):
    scheme = config.get("dit_quant_scheme", "Default") if quantized else "Default"
    raw_keys = list(weight_dict.keys())
    renamed = {}
    for raw_key in raw_keys:
        tensor = weight_dict.pop(raw_key)
        key = raw_key.removeprefix(_DIFFUSION_MODEL_PREFIX)
        if key == "scaled_fp8":
            continue
        if key.endswith(".scale_weight"):
            key = f"{key.removesuffix('.scale_weight')}.weight_scale"
        elif key.endswith(".scale_input"):
            key = f"{key.removesuffix('.scale_input')}.input_scale"
        if not quantized and key.endswith((".weight_scale", ".input_scale")):
            continue
        if key in renamed:
            raise ValueError(f"Duplicate Qwen-Image checkpoint key after normalization: {key}")
        renamed[key] = tensor
    weight_dict.update(renamed)
    renamed.clear()

    for key in list(weight_dict.keys()):
        tensor = weight_dict[key]
        if tensor.dtype not in _FP8_DTYPES:
            continue
        if not quantized or scheme == "Default" or not _is_qwen_linear_weight(key, tensor):
            target_dtype = sensitive_dtype if infer_dtype != sensitive_dtype and any(pattern in key for pattern in sensitive_layer) else infer_dtype
            weight_dict[key] = tensor.to(dtype=target_dtype)

    if not quantized or scheme == "Default":
        return weight_dict

    if scheme in _PER_CHANNEL_FP8_SCHEMES:
        for key, tensor in list(weight_dict.items()):
            if tensor.dtype not in _FP8_DTYPES or not _is_qwen_linear_weight(key, tensor):
                continue
            out_features = tensor.shape[0]
            scale_key = f"{key.removesuffix('.weight')}.weight_scale"
            scale = weight_dict.get(scale_key)
            if scale is None:
                weight_dict[scale_key] = torch.ones((out_features, 1), dtype=torch.float32, device=tensor.device)
            elif scale.numel() == 1:
                weight_dict[scale_key] = scale.to(dtype=torch.float32, device=tensor.device).reshape(1, 1).expand(out_features, 1).contiguous()
            elif scale.ndim == 1 and scale.numel() == out_features:
                weight_dict[scale_key] = scale.to(dtype=torch.float32, device=tensor.device).unsqueeze(1).contiguous()
            elif scale.dtype != torch.float32 or scale.device != tensor.device:
                weight_dict[scale_key] = scale.to(dtype=torch.float32, device=tensor.device)
    elif scheme == "fp8-pertensor":
        for key, tensor in list(weight_dict.items()):
            if tensor.dtype not in _FP8_DTYPES or not _is_qwen_linear_weight(key, tensor):
                continue
            out_features = tensor.shape[0]
            prefix = key.removesuffix(".weight")
            scale_key = f"{prefix}.weight_scale"
            input_scale_key = f"{prefix}.input_scale"
            scale = weight_dict.get(scale_key)
            if scale is None:
                weight_dict[scale_key] = torch.ones((1,), dtype=torch.float32, device=tensor.device)
            else:
                scale = scale.to(dtype=torch.float32, device=tensor.device)
                if scale.ndim == 2 and scale.shape == (out_features, 1):
                    scale = scale.t().contiguous()
                elif scale.numel() == 1:
                    scale = scale.reshape(1)
                weight_dict[scale_key] = scale
            input_scale = weight_dict.get(input_scale_key)
            if input_scale is None:
                raise ValueError(f"fp8-pertensor requires calibrated '{input_scale_key}' in checkpoint; use 'fp8-triton' for checkpoints without static activation scales")
            weight_dict[input_scale_key] = input_scale.to(dtype=torch.float32, device=tensor.device).reshape(1)

    return weight_dict
