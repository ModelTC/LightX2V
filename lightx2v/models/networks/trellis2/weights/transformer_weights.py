# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License; see lightx2v/models/networks/trellis2/LICENSE.

import torch
from trellis2.modules.transformer.blocks import AbsolutePositionEmbedder

from lightx2v.common.modules.weight_module import WeightModule, WeightModuleList
from lightx2v.common.ops.sparse.attention.packed import PackedAttention
from lightx2v.common.ops.sparse.attention.rope import RotaryPositionEmbedder, SparseRotaryPositionEmbedder
from lightx2v.utils.registry_factory import LN_WEIGHT_REGISTER, MM_WEIGHT_REGISTER, TENSOR_REGISTER


def linear(prefix, incoming, outgoing, bias=True):
    op = MM_WEIGHT_REGISTER["torch-linear-autocast"](prefix + ".weight", prefix + ".bias" if bias else None)
    op.weight_shape, op.bias_shape = (outgoing, incoming), (outgoing,)
    return op


def norm(prefix, channels, affine=False):
    op = LN_WEIGHT_REGISTER["torch"](prefix + ".weight" if affine else None, prefix + ".bias" if affine else None, eps=1e-6)
    op.infer_dtype = op.sensitive_layer_dtype = torch.float32
    op.weight_shape = op.bias_shape = (channels,)
    return op


def tensor(name, shape):
    op = TENSOR_REGISTER["Default"](name)
    op.tensor_shape = shape
    return op


class RMSNormWeights(WeightModule):
    def __init__(self, prefix, dim, heads):
        super().__init__()
        self.scale = dim**0.5
        self.register_parameter("gamma", tensor(prefix + ".gamma", (heads, dim)))


class AttentionWeights(WeightModule):
    def __init__(self, prefix, channels, heads, context_channels, cross, use_rope, qk_norm, backend):
        super().__init__()
        self.num_heads = heads
        self._type = "cross" if cross else "self"
        self.use_rope = use_rope
        self.qk_rms_norm = qk_norm
        self.add_module("attention", PackedAttention(backend))
        if cross:
            self.add_module("to_q", linear(prefix + ".to_q", channels, channels))
            self.add_module("to_kv", linear(prefix + ".to_kv", context_channels, channels * 2))
        else:
            self.add_module("to_qkv", linear(prefix + ".to_qkv", channels, channels * 3))
        if qk_norm:
            self.add_module("q_rms_norm", RMSNormWeights(prefix + ".q_rms_norm", channels // heads, heads))
            self.add_module("k_rms_norm", RMSNormWeights(prefix + ".k_rms_norm", channels // heads, heads))
        if use_rope:
            self.rope = SparseRotaryPositionEmbedder(channels // heads)
        self.add_module("to_out", linear(prefix + ".to_out", channels, channels))


class MLPWeights(WeightModule):
    def __init__(self, prefix, channels, hidden, output=None, first=0, last=2):
        super().__init__()
        self.add_module("first", linear(f"{prefix}.{first}", channels, hidden))
        self.add_module("last", linear(f"{prefix}.{last}", hidden, output or channels))


class BlockWeights(WeightModule):
    def __init__(self, prefix, config, heads, backend):
        super().__init__()
        channels = config["model_channels"]
        self.share_mod = config.get("share_mod", False)
        for name, affine in [("norm1", False), ("norm2", True), ("norm3", False)]:
            self.add_module(name, norm(prefix + "." + name, channels, affine))
        for name, cross in [("self_attn", False), ("cross_attn", True)]:
            qk = config.get("qk_rms_norm_cross" if cross else "qk_rms_norm", False)
            self.add_module(name, AttentionWeights(prefix + "." + name, channels, heads, config["cond_channels"], cross, config.get("pe_mode", "ape") == "rope" and not cross, qk, backend))
        self.add_module("mlp", MLPWeights(prefix + ".mlp.mlp", channels, int(channels * config.get("mlp_ratio", 4))))
        if self.share_mod:
            self.register_parameter("modulation", tensor(prefix + ".modulation", (6 * channels,)))
        else:
            self.add_module("adaLN_modulation", linear(prefix + ".adaLN_modulation.1", channels, 6 * channels))


class FlowWeights(WeightModule):
    """Released dense/sparse flow architecture, described by checkpoint JSON."""

    def __init__(self, config, sparse, backend):
        super().__init__()
        self.sparse = sparse
        self.resolution = config["resolution"]
        self.in_channels = config["in_channels"]
        channels = config["model_channels"]
        self.pe_mode = config.get("pe_mode", "ape")
        self.share_mod = config.get("share_mod", False)
        heads = config.get("num_heads") or channels // config.get("num_head_channels", 64)
        self.add_module("input_layer", linear("input_layer", self.in_channels, channels))
        self.add_module("out_layer", linear("out_layer", channels, config["out_channels"]))
        self.add_module("t_embedder", MLPWeights("t_embedder.mlp", 256, channels, output=channels))
        self.t_embedder.frequency_embedding_size = 256
        # The shared modulation projects in FP32, before the torso dtype cast.
        if self.share_mod:
            self.add_module("adaLN_modulation", linear("adaLN_modulation.1", channels, 6 * channels))
        self.add_module("blocks", WeightModuleList([BlockWeights(f"blocks.{i}", config, heads, backend) for i in range(config["num_blocks"])]))
        self.rope_phases = None
        if sparse:
            if self.pe_mode == "ape":
                self.pos_embedder = AbsolutePositionEmbedder(channels)
        else:
            coords = torch.stack(torch.meshgrid(*[torch.arange(self.resolution, device="cpu")] * 3, indexing="ij"), dim=-1).reshape(-1, 3)
            if self.pe_mode == "ape":
                self.pos_emb = AbsolutePositionEmbedder(channels)(coords)
            else:
                self.rope_phases = RotaryPositionEmbedder(channels // heads)(coords)

    def load(self, state):
        expected = {}
        for _, op in self.named_weight_leaves():
            for kind in ("weight", "bias", "tensor"):
                name = getattr(op, kind + "_name", None)
                if name is not None:
                    expected[name] = getattr(op, kind + "_shape")
        missing, unexpected = expected.keys() - state.keys(), state.keys() - expected.keys()
        if missing or unexpected:
            raise ValueError(f"TRELLIS checkpoint keys differ: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        for name, shape in expected.items():
            if tuple(state[name].shape) != tuple(shape):
                raise ValueError(f"TRELLIS checkpoint shape differs for {name}: expected {shape}, got {state[name].shape}")
        super().load(state)
