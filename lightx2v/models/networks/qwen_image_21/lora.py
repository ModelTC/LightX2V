"""Qwen-Image-2.1 metadata and TP adapters for the shared LoRA loader."""

from lightx2v.common.checkpoint.lora import prepare_diffusers_lora
from lightx2v.models.networks.lora_adapter import TransformerLoraAdapter


def validate_lora_config(config):
    loras = config.get("lora_configs") or []
    if config.get("lora_mode", "merge") == "separate" and len(loras) != 1:
        raise ValueError("qwen_image_21 dynamic LoRA requires exactly one lora_configs entry")
    if loras:
        for key in ("dit_quantized", "weight_auto_quant", "shared_cpu_weights", "dit_disk_streaming"):
            if config.get(key):
                raise ValueError(f"qwen_image_21 LoRA does not support {key}")


def prepare_lora_weights(model, path, weights):
    weights, pairs = prepare_diffusers_lora(path, weights, model.config.get("lora_configs"))
    shapes = model._lora_weight_shapes if hasattr(model, "_lora_weight_shapes") else {key: value.shape for key, value in model.original_weight_dict.items()}
    for key, pair in pairs.items():
        down, up = weights[pair["down_key"]], weights[pair["up_key"]]
        # Validate against the local checkpoint, leaving factors unsharded for
        # dynamic MMWeightTP registration. Merged loading shards them below.
        shape = [up.shape[0], down.shape[1]]
        split = model._tp_split_type(key) if model.use_tp else None
        if split:
            dim = 1 if split == "row" else 0
            if shape[dim] % model.tp_size:
                raise ValueError(f"Cannot shard Qwen-Image-2.1 LoRA: {key}")
            shape[dim] //= model.tp_size
        if tuple(shape) != tuple(shapes.get(key, ())):
            raise ValueError(f"Qwen-Image-2.1 LoRA target or shape mismatch: {key}")
        if pair["base_key"] + ".alpha" not in weights:
            raise ValueError(f"Qwen-Image-2.1 LoRA requires a positive finite alpha: {key}")
    return weights


class QwenImage21LoraAdapter(TransformerLoraAdapter):
    def _load_lora_file(self, file_path):
        weights = super()._load_lora_file(file_path)
        if self.model.use_tp:
            for key, pair in self.lora_loader.extract_lora_pairs(weights).items():
                split = self.model._tp_split_type(key)
                if split:
                    factor = pair["down_key"] if split == "row" else pair["up_key"]
                    weights[factor] = weights[factor].chunk(self.model.tp_size, dim=1 if split == "row" else 0)[self.model.tp_rank].contiguous()
        return weights
