from lightx2v.common.modules.weight_module import WeightModule, WeightModuleList
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER, MM_WEIGHT_REGISTER, RMS_WEIGHT_REGISTER, ROPE_REGISTER


def linear(name, bias=True):
    return MM_WEIGHT_REGISTER["Default"](name + ".weight", name + ".bias" if bias else None)


def norm(name):
    return RMS_WEIGHT_REGISTER["fp32_variance"](name + ".weight", eps=1e-6)


class MossBlockWeights(WeightModule):
    def __init__(self, config, prefix, *, text=False):
        super().__init__()
        for name in ("norm1", "norm2", "q_norm", "k_norm"):
            self.add_module(name, norm(f"{prefix}.{name}"))
        if text:
            for name in ("qkv", "proj", "ffn_up", "ffn_gate", "ffn_down"):
                self.add_module(name, linear(f"{prefix}.{name}"))
        else:
            for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
                self.add_module(name, linear(f"{prefix}.proj.{name}", bias=False))
        self.add_module("rope", ROPE_REGISTER["torch_real_rope"](layout="split_half", compute_dtype=GET_DTYPE()))
        self.add_module("attn", ATTN_WEIGHT_REGISTER[config.get("attn_type", "torch_sdpa")]())
        if not text and config.get("seq_parallel", False):
            self.add_module("ulysses", ATTN_WEIGHT_REGISTER["ulysses"]())


class MossPreWeights(WeightModule):
    def __init__(self, config):
        super().__init__()
        self.add_module("image", linear("video_embedder"))
        self.add_module("text", linear("text_embedder.proj"))
        self.add_module("text_blocks", WeightModuleList(MossBlockWeights(config, f"text_embedder.blocks.{i}", text=True) for i in range(2)))
        self.add_module("time_in", linear("time_embedding.0"))
        self.add_module("time_out", linear("time_embedding.2"))
        self.add_module("modulation", linear("shared_block_modulation"))


class MossTransformerWeights(WeightModule):
    def __init__(self, config):
        super().__init__()
        self.add_module("blocks", WeightModuleList(MossBlockWeights(config, f"layers.{i}") for i in range(config["num_layers"])))


class MossPostWeights(WeightModule):
    def __init__(self, config):
        super().__init__()
        self.add_module("modulation", linear("video_head_modulation"))
        self.add_module("norm", norm("final_norm_video"))
        self.add_module("out", linear("final_linear_video", bias=False))
