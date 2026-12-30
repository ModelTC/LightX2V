import gc

import torch
from loguru import logger
from safetensors import safe_open

from lightx2v.common.checkpoint.lora import LoRALoader
from lightx2v.utils.envs import GET_LORA_DTYPE
from lightx2v_platform.base.global_var import AI_DEVICE


class LoraAdapter:
    def __init__(self, model, key_mapping_rules=None):
        self.model = model
        self.lora_loader = LoRALoader(key_mapping_rules=key_mapping_rules)
        self.lora_dtype = GET_LORA_DTYPE()
        logger.info("LoRA merge computation dtype: {}", self.lora_dtype)
        self.device = torch.device(AI_DEVICE) if not self.model.config.get("cpu_offload", False) else torch.device("cpu")

    def _load_lora_file(self, file_path):
        dtype = self.lora_dtype
        with safe_open(file_path, framework="pt") as f:
            tensor_dict = {key: f.get_tensor(key).to(dtype).to(self.device) for key in f.keys()}
        return tensor_dict

    def apply_lora(self, lora_configs, model_type=None):
        if not hasattr(self.model, "original_weight_dict"):
            logger.error("Model does not have 'original_weight_dict'. Cannot apply LoRA.")
            return False

        model_name = model_type or type(self.model).__name__
        for lora_config in lora_configs:
            path = lora_config["path"]
            lora_weights = self._load_lora_file(path)
            lora_strength = lora_config.get("strength", 1.0)
            applied = self.lora_loader.apply_lora(
                weight_dict=self.model.original_weight_dict,
                lora_weights=lora_weights,
                strength=lora_strength,
                lora_dtype=self.lora_dtype,
            )
            if applied:
                logger.info("Applied {} LoRA adjustments to {} from {} (strength={})", applied, model_name, path, lora_strength)
            else:
                logger.warning("No LoRA weights from {} were applied to {}", path, model_name)
            del lora_weights
            gc.collect()

        self.model._apply_weights(self.model.original_weight_dict)
        gc.collect()
        torch.cuda.empty_cache()


class TransformerLoraAdapter(LoraAdapter):
    """Use the transformer's separate-mode reader for merged LoRA as well."""

    def _load_lora_file(self, file_path):
        return self.model._load_lora_file(file_path, dtype=self.lora_dtype)
