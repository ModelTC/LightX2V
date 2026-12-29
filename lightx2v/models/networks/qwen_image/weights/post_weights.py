from lightx2v.common.modules.weight_module import WeightModule
from lightx2v.models.networks.qwen_image.weights.quant_utils import create_qwen_mm_weight
from lightx2v.utils.registry_factory import LN_WEIGHT_REGISTER


class QwenImagePostWeights(WeightModule):
    def __init__(self, config, weight_dict=None):
        super().__init__()
        self.task = config["task"]
        self.config = config
        self.mm_type = config.get("dit_quant_scheme", "Default") if config.get("dit_quantized", False) else "Default"
        # norm_out
        self.add_module(
            "norm_out_linear",
            create_qwen_mm_weight(
                "norm_out.linear.weight",
                "norm_out.linear.bias",
                self.mm_type,
                self.config,
                weight_dict,
            ),
        )
        self.add_module("norm_out", LN_WEIGHT_REGISTER[config.get("layer_norm_type", "torch")](eps=1e-6))

        # proj_out
        self.add_module(
            "proj_out_linear",
            create_qwen_mm_weight(
                "proj_out.weight",
                "proj_out.bias",
                self.mm_type,
                self.config,
                weight_dict,
            ),
        )

    def to_cpu(self, non_blocking=True):
        for module in self._modules.values():
            if module is not None and hasattr(module, "to_cpu"):
                module.to_cpu(non_blocking=non_blocking)

    def to_cuda(self, non_blocking=True):
        for module in self._modules.values():
            if module is not None and hasattr(module, "to_cuda"):
                module.to_cuda(non_blocking=non_blocking)
