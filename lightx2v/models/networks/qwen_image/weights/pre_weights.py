from lightx2v.common.modules.weight_module import WeightModule
from lightx2v.models.networks.qwen_image.weights.quant_utils import create_qwen_mm_weight
from lightx2v.utils.registry_factory import EMBEDDING_WEIGHT_REGISTER, RMS_WEIGHT_REGISTER


class QwenImagePreWeights(WeightModule):
    def __init__(self, config, weight_dict=None):
        super().__init__()
        self.config = config
        self.mm_type = config.get("dit_quant_scheme", "Default") if config.get("dit_quantized", False) else "Default"
        # img_in
        self.add_module(
            "img_in",
            create_qwen_mm_weight("img_in.weight", "img_in.bias", self.mm_type, self.config, weight_dict),
        )
        # txt_in
        self.add_module(
            "txt_in",
            create_qwen_mm_weight("txt_in.weight", "txt_in.bias", self.mm_type, self.config, weight_dict),
        )
        # txt_norm
        self.add_module("txt_norm", RMS_WEIGHT_REGISTER["fp32_variance"]("txt_norm.weight"))
        # time_text_embed
        self.add_module(
            "time_text_embed_timestep_embedder_linear_1",
            create_qwen_mm_weight(
                "time_text_embed.timestep_embedder.linear_1.weight",
                "time_text_embed.timestep_embedder.linear_1.bias",
                self.mm_type,
                self.config,
                weight_dict,
            ),
        )
        self.add_module(
            "time_text_embed_timestep_embedder_linear_2",
            create_qwen_mm_weight(
                "time_text_embed.timestep_embedder.linear_2.weight",
                "time_text_embed.timestep_embedder.linear_2.bias",
                self.mm_type,
                self.config,
                weight_dict,
            ),
        )
        self.is_layered = self.config.get("layered", False)
        if self.is_layered:
            self.add_module("time_text_embed_addition_t_embedding", EMBEDDING_WEIGHT_REGISTER["Default"]("time_text_embed.addition_t_embedding.weight"))

    def to_cpu(self, non_blocking=True):
        for module in self._modules.values():
            if module is not None and hasattr(module, "to_cpu"):
                module.to_cpu(non_blocking=non_blocking)

    def to_cuda(self, non_blocking=True):
        for module in self._modules.values():
            if module is not None and hasattr(module, "to_cuda"):
                module.to_cuda(non_blocking=non_blocking)
