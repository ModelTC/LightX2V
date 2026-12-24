from lightx2v.common.modules.weight_module import WeightModule, WeightModuleList
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER, LN_WEIGHT_REGISTER, MM_WEIGHT_REGISTER, RMS_WEIGHT_REGISTER, ROPE_REGISTER, TENSOR_REGISTER


def linear(name, *, bias=True, buffer=False):
    return MM_WEIGHT_REGISTER["Default"](f"{name}.weight", f"{name}.bias" if bias else None, create_cuda_buffer=buffer)


class IdeogramPreWeights(WeightModule):
    def __init__(self, config):
        super().__init__()
        self.add_module("input_proj", linear("input_proj"))
        self.add_module("ref_proj", linear("ref_latent_proj"))
        self.add_module("text_norm", RMS_WEIGHT_REGISTER["torch_native"]("llm_cond_norm.weight", eps=1e-6))
        self.add_module("text_proj", linear("llm_cond_proj"))
        self.add_module("time_in", linear("t_embedding.mlp_in"))
        self.add_module("time_out", linear("t_embedding.mlp_out"))
        self.add_module("adaln_proj", linear("adaln_proj"))
        self.add_module("image_indicator", TENSOR_REGISTER["Default"]("embed_image_indicator.weight"))
        self.add_module("ref_indicator", TENSOR_REGISTER["Default"]("reference_latent_indicator.weight"))


class IdeogramBlock(WeightModule):
    def __init__(self, index, config, buffer=False):
        super().__init__()
        prefix = f"layers.{index}."
        self.add_module("modulation", linear(prefix + "adaln_modulation", buffer=buffer))
        for name in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"):
            self.add_module(name, RMS_WEIGHT_REGISTER["torch_native"](prefix + name + ".weight", create_cuda_buffer=buffer, eps=config["norm_eps"]))
        for name in ("norm_q", "norm_k"):
            self.add_module(name, RMS_WEIGHT_REGISTER["torch_native"](prefix + "attention." + name + ".weight", create_cuda_buffer=buffer, eps=1e-5))
        for name in ("to_q", "to_k", "to_v"):
            self.add_module(name, linear(prefix + "attention." + name, bias=False, buffer=buffer))
        self.add_module("rope", ROPE_REGISTER["torch_real_rope"](layout="split_half", compute_dtype=GET_DTYPE()))
        self.add_module("attention", ATTN_WEIGHT_REGISTER[config.get("attn_type", "torch_sdpa")]())
        if config.get("seq_parallel", False):
            self.add_module("ulysses", ATTN_WEIGHT_REGISTER["ulysses"]())
        self.add_module("to_out", linear(prefix + "attention.to_out.0", bias=False, buffer=buffer))
        for name in ("w1", "w2", "w3"):
            self.add_module(name, linear(prefix + "feed_forward." + name, bias=False, buffer=buffer))


class IdeogramTransformerWeights(WeightModule):
    def __init__(self, config):
        super().__init__()
        if config.get("cpu_offload", False):
            # Create device slots before loading the CPU blocks consumes their checkpoint entries.
            self.add_module("offload_block_cuda_buffers", WeightModuleList(IdeogramBlock(i, config, buffer=True) for i in range(2)))
            self.offload_phase_cuda_buffers = None
        self.add_module("blocks", WeightModuleList(IdeogramBlock(i, config) for i in range(config["num_layers"])))


class IdeogramPostWeights(WeightModule):
    def __init__(self, config):
        super().__init__()
        self.add_module("norm", LN_WEIGHT_REGISTER["torch"](eps=1e-6))
        self.add_module("modulation", linear("final_layer.adaln_modulation"))
        self.add_module("linear", linear("final_layer.linear"))
