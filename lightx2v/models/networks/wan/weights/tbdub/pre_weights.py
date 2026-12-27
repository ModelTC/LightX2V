from lightx2v.common.modules.weight_module import WeightModule, WeightModuleList
from lightx2v.models.networks.wan.weights.pre_weights import WanPreWeights
from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER, LN_WEIGHT_REGISTER, MM_WEIGHT_REGISTER, TENSOR_REGISTER


class TBDubAudioProjectionLayer(WeightModule):
    """Checkpoint-native HuBERT projection block (attention followed by GEGLU)."""

    def __init__(self, config, index):
        super().__init__()
        prefix = f"audio_embedding.layers.{index}"
        linear = MM_WEIGHT_REGISTER[config.get("tbdub_projection_scheme", "Default")]
        for name in ("norm1", "norm2"):
            self.add_module(name, LN_WEIGHT_REGISTER[config.get("layer_norm_type", "torch")](f"{prefix}.{name}.weight", f"{prefix}.{name}.bias", eps=1e-5))
        for name in ("q", "k", "v"):
            self.add_module(name, linear(f"{prefix}.attn.to_{name}.weight", None))
        for name, suffix in (("out", "attn.to_out.0"), ("ff_in", "ff.net.0.proj"), ("ff_out", "ff.net.2")):
            self.add_module(name, linear(f"{prefix}.{suffix}.weight", f"{prefix}.{suffix}.bias"))
        self.add_module("position", TENSOR_REGISTER["Default"](f"{prefix}.pos_embed.pe"))
        self.add_module("attn", ATTN_WEIGHT_REGISTER[config["cross_attn_1_type"]]())


class TBDubPreWeights(WanPreWeights):
    def __init__(self, config):
        super().__init__(config)
        linear = MM_WEIGHT_REGISTER[config.get("tbdub_projection_scheme", "Default")]
        if config.get("tbdub_projection_scheme"):
            for name in ("text_embedding_0", "text_embedding_2", "time_embedding_0", "time_embedding_2", "time_projection_1"):
                module = getattr(self, name)
                self.add_module(name, linear(module.weight_name, module.bias_name))
        for name in ("proj_in", "proj_out"):
            self.add_module(f"audio_{name}", linear(f"audio_embedding.{name}.weight", f"audio_embedding.{name}.bias"))
        self.add_module("audio_layers", WeightModuleList([TBDubAudioProjectionLayer(config, index) for index in range(config.get("audio_projection_layers", 4))]))
