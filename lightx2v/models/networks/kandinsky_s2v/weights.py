from lightx2v.common.modules.weight_module import WeightModule, WeightModuleList
from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER, MM_WEIGHT_REGISTER, TENSOR_REGISTER


def linear(prefix, mm_type="Default", *, bias=True, buffer=False):
    return MM_WEIGHT_REGISTER[mm_type](f"{prefix}.weight", f"{prefix}.bias" if bias else None, create_cuda_buffer=buffer)


def tensor(name, *, buffer=False):
    return TENSOR_REGISTER["Default"](name, create_cuda_buffer=buffer)


class EmbeddingWeights(WeightModule):
    """Linear projection followed by an FP32 LayerNorm."""

    def __init__(self, prefix):
        super().__init__()
        self.add_module("in_layer", linear(f"{prefix}.in_layer"))
        self.add_module("norm_weight", tensor(f"{prefix}.norm.weight"))
        self.add_module("norm_bias", tensor(f"{prefix}.norm.bias"))


class AttentionWeights(WeightModule):
    def __init__(self, prefix, attn_type, *, buffer=False, parallel=False):
        super().__init__()
        for name in ("to_query", "to_key", "to_value", "out_layer"):
            self.add_module(name, linear(f"{prefix}.{name}", buffer=buffer))
        self.add_module("query_norm", tensor(f"{prefix}.query_norm.weight", buffer=buffer))
        self.add_module("key_norm", tensor(f"{prefix}.key_norm.weight", buffer=buffer))
        self.add_module("calculate", ATTN_WEIGHT_REGISTER[attn_type]())
        if parallel:
            self.add_module("calculate_parallel", ATTN_WEIGHT_REGISTER["ulysses"]())


class FeedForwardWeights(WeightModule):
    def __init__(self, prefix, *, buffer=False):
        super().__init__()
        self.add_module("in_layer", linear(f"{prefix}.in_layer", bias=False, buffer=buffer))
        self.add_module("out_layer", linear(f"{prefix}.out_layer", bias=False, buffer=buffer))


class TextBlockWeights(WeightModule):
    def __init__(self, index, attn_type):
        super().__init__()
        prefix = f"text_transformer_blocks.{index}"
        self.add_module("modulation", linear(f"{prefix}.text_modulation.out_layer", "Default-ForceFp32"))
        self.add_module("self_attention", AttentionWeights(f"{prefix}.self_attention", attn_type))
        self.add_module("feed_forward", FeedForwardWeights(f"{prefix}.feed_forward"))


class AudioBlockWeights(WeightModule):
    def __init__(self, index, attn_type):
        super().__init__()
        prefix = f"audio_transformer_blocks.{index}"
        self.add_module("self_attention_norm_weight", tensor(f"{prefix}.self_attention_norm.weight"))
        self.add_module("self_attention_norm_bias", tensor(f"{prefix}.self_attention_norm.bias"))
        self.add_module("self_attention", AttentionWeights(f"{prefix}.self_attention", attn_type))
        self.add_module("feed_forward_norm_weight", tensor(f"{prefix}.feed_forward_norm.weight"))
        self.add_module("feed_forward_norm_bias", tensor(f"{prefix}.feed_forward_norm.bias"))
        self.add_module("feed_forward", FeedForwardWeights(f"{prefix}.feed_forward"))


class VisualBlockWeights(WeightModule):
    """A visual block; blocks listed in ``audio_inject_layers`` add the frame-aligned speech cross-attention."""

    def __init__(self, index, config, *, enable_audio, buffer=False):
        super().__init__()
        prefix = f"visual_transformer_blocks.{index}"
        attn_type = config["attn_type"]
        self.add_module("modulation", linear(f"{prefix}.visual_modulation.out_layer", "Default-ForceFp32", buffer=buffer))
        self.add_module("self_attention", AttentionWeights(f"{prefix}.self_attention", attn_type, buffer=buffer, parallel=config.get("seq_parallel", False)))
        self.add_module("cross_attention", AttentionWeights(f"{prefix}.cross_attention", attn_type, buffer=buffer))
        if enable_audio:
            self.add_module("audio_norm_weight", tensor(f"{prefix}.cross_attention_norm_v2a.weight", buffer=buffer))
            self.add_module("audio_norm_bias", tensor(f"{prefix}.cross_attention_norm_v2a.bias", buffer=buffer))
            # The speech groups differ in length, so this attention takes a padding mask.
            self.add_module("audio_attention", AttentionWeights(f"{prefix}.cross_attention_v2a", "torch_sdpa", buffer=buffer))
        self.add_module("feed_forward", FeedForwardWeights(f"{prefix}.feed_forward", buffer=buffer))


class KandinskyS2VPreWeights(WeightModule):
    """Conditioning embeddings plus the text and speech towers, which stay on the device under block offload."""

    def __init__(self, config):
        super().__init__()
        attn_type = config["attn_type"]
        self.add_module("time_in", linear("time_embeddings.in_layer", "Default-ForceFp32"))
        self.add_module("time_out", linear("time_embeddings.out_layer", "Default-ForceFp32"))
        self.add_module("text", EmbeddingWeights("text_embeddings"))
        self.add_module("pooled_text", EmbeddingWeights("pooled_text_embeddings"))
        self.add_module("audio", EmbeddingWeights("audio_embeddings"))
        for name in ("visual_embeddings", "visual_embeddings_proj1x", "visual_embeddings_proj2x", "visual_embeddings_proj4x"):
            self.add_module(name, linear(f"{name}.in_layer"))
        self.add_module("mask_embeddings", tensor("mask_embeddings.weight"))
        self.add_module("text_blocks", WeightModuleList([TextBlockWeights(i, attn_type) for i in range(config["num_text_blocks"])]))
        self.add_module("audio_blocks", WeightModuleList([AudioBlockWeights(i, attn_type) for i in range(config["num_audio_blocks"])]))


class KandinskyS2VTransformerWeights(WeightModule):
    def __init__(self, config):
        super().__init__()
        audio_layers = set(config["audio_inject_layers"])
        if config.get("cpu_offload", False):
            # Both device slots carry the speech cross-attention, named after an audio block so that the buffers
            # take its shapes; loading a block without it leaves those weights unset for that block. Registered
            # before the blocks, which consume their checkpoint tensors as they load.
            source = min(audio_layers)
            buffers = WeightModuleList([VisualBlockWeights(source, config, enable_audio=True, buffer=True) for _ in range(2)])
            self.add_module("offload_block_cuda_buffers", buffers)
            self.offload_phase_cuda_buffers = None
        blocks = [VisualBlockWeights(i, config, enable_audio=i in audio_layers) for i in range(config["num_visual_blocks"])]
        self.add_module("blocks", WeightModuleList(blocks))


class KandinskyS2VPostWeights(WeightModule):
    def __init__(self, config):
        super().__init__()
        self.add_module("modulation", linear("out_layer.modulation.out_layer", "Default-ForceFp32"))
        self.add_module("out_layer", linear("out_layer.out_layer"))
