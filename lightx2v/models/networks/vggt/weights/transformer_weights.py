# Copyright (c) Meta Platforms, Inc. and affiliates.
# See lightx2v/models/networks/vggt/LICENSE.txt.
# ViT layer portions retain the Apache-2.0 licensing of the source implementation.

import torch
from torch import nn

from lightx2v.common.modules.weight_module import WeightModule, WeightModuleList
from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER, CONV2D_WEIGHT_REGISTER, LN_WEIGHT_REGISTER, MM_WEIGHT_REGISTER, TENSOR_REGISTER


def _linear(prefix, in_features, out_features, bias=True, backend="Default"):
    op = MM_WEIGHT_REGISTER[backend](f"{prefix}.weight", f"{prefix}.bias" if bias else None)
    op.weight_shape = (out_features, in_features)
    op.bias_shape = (out_features,)
    return op


def _norm(dim, prefix=None, eps=1e-5):
    op = LN_WEIGHT_REGISTER["torch"](f"{prefix}.weight" if prefix else None, f"{prefix}.bias" if prefix else None, eps=eps)
    # Keep the source LayerNorm policy: no additional input or output cast.
    op.infer_dtype = op.sensitive_layer_dtype = torch.float32
    op.weight_shape = op.bias_shape = (dim,)
    return op


def _conv(prefix, in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True):
    op = CONV2D_WEIGHT_REGISTER["Default"](f"{prefix}.weight", f"{prefix}.bias" if bias else None, stride=stride, padding=padding)
    op.weight_shape = (out_channels, in_channels, kernel_size, kernel_size)
    op.bias_shape = (out_channels,)
    return op


def _tensor(name, shape):
    op = TENSOR_REGISTER["Default"](name)
    op.tensor_shape = shape
    return op


class LayerScaleWeights(WeightModule):
    def __init__(self, prefix, dim, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.register_parameter("gamma", _tensor(f"{prefix}.gamma", (dim,)))


class PatchEmbedWeights(WeightModule):
    def __init__(self, prefix, img_size=518, patch_size=14, embed_dim=1024):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.num_patches = (img_size // patch_size) ** 2
        self.add_module("proj", _conv(f"{prefix}.proj", 3, embed_dim, patch_size, stride=self.patch_size))


class RotaryPositionEmbedding2DWeights:
    def __init__(self, frequency=100.0, scaling_factor=1.0):
        self.base_frequency = frequency
        self.scaling_factor = scaling_factor
        self.frequency_cache = {}


class MlpWeights(WeightModule):
    def __init__(self, prefix, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, bias=True, backend="Default"):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.add_module("fc1", _linear(f"{prefix}.fc1", in_features, hidden_features, bias, backend))
        self.act = act_layer()
        self.add_module("fc2", _linear(f"{prefix}.fc2", hidden_features, out_features, bias, backend))


class AttentionWeights(WeightModule):
    def __init__(self, prefix, dim, num_heads=8, qkv_bias=True, proj_bias=True, qk_norm=False, rope=None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.add_module("qkv", _linear(f"{prefix}.qkv", dim, dim * 3, qkv_bias))
        self.register_parameter("q_norm", _norm(self.head_dim, f"{prefix}.q_norm") if qk_norm else None)
        self.register_parameter("k_norm", _norm(self.head_dim, f"{prefix}.k_norm") if qk_norm else None)
        self.add_module("proj", _linear(f"{prefix}.proj", dim, dim, proj_bias))
        self.rope = rope
        self.add_module("attention", ATTN_WEIGHT_REGISTER["torch_sdpa"]())


class BlockWeights(WeightModule):
    def __init__(self, prefix, dim, num_heads, init_values=None, norm_eps=1e-5, qk_norm=False, rope=None):
        super().__init__()
        self.register_parameter("norm1", _norm(dim, f"{prefix}.norm1", norm_eps))
        self.add_module("attn", AttentionWeights(f"{prefix}.attn", dim, num_heads=num_heads, qk_norm=qk_norm, rope=rope))
        self.add_module("ls1", LayerScaleWeights(f"{prefix}.ls1", dim) if init_values else None)
        self.register_parameter("norm2", _norm(dim, f"{prefix}.norm2", norm_eps))
        self.add_module("mlp", MlpWeights(f"{prefix}.mlp", dim, hidden_features=dim * 4))
        self.add_module("ls2", LayerScaleWeights(f"{prefix}.ls2", dim) if init_values else None)


class DinoVisionTransformerWeights(WeightModule):
    """The ViT-L/14 patch encoder from the released VGGT-1B checkpoint."""

    def __init__(self, prefix, img_size=518, patch_size=14):
        super().__init__()
        self.patch_size = patch_size
        self.add_module("patch_embed", PatchEmbedWeights(f"{prefix}.patch_embed", img_size=img_size, patch_size=patch_size))
        for name, shape in (("cls_token", (1, 1, 1024)), ("pos_embed", (1, self.patch_embed.num_patches + 1, 1024)), ("register_tokens", (1, 4, 1024))):
            self.register_parameter(name, _tensor(f"{prefix}.{name}", shape))
        self.add_module("blocks", WeightModuleList([BlockWeights(f"{prefix}.blocks.{i}", 1024, num_heads=16, norm_eps=1e-6, init_values=1.0) for i in range(24)]))
        self.register_parameter("norm", _norm(1024, f"{prefix}.norm", eps=1e-6))


class AggregatorWeights(WeightModule):
    """Alternate frame and global attention, retaining the four DPT feature levels."""

    def __init__(self, prefix="aggregator", img_size=518, patch_size=14, embed_dim=1024):
        super().__init__()
        self.patch_size = patch_size
        self.add_module("patch_embed", DinoVisionTransformerWeights(f"{prefix}.patch_embed", img_size=img_size, patch_size=patch_size))
        self.rope = RotaryPositionEmbedding2DWeights(frequency=100)
        for name in ("frame_blocks", "global_blocks"):
            self.add_module(name, WeightModuleList([BlockWeights(f"{prefix}.{name}.{i}", embed_dim, num_heads=16, init_values=0.01, qk_norm=True, rope=self.rope) for i in range(24)]))
        for name, shape in (("camera_token", (1, 2, 1, embed_dim)), ("register_token", (1, 2, 4, embed_dim))):
            self.register_parameter(name, _tensor(f"{prefix}.{name}", shape))
        self.patch_start_idx = 5
        self.cached_layers = {4, 11, 17, 23}


class CameraHeadWeights(WeightModule):
    """Camera parameters and the weights for iterative pose refinement."""

    def __init__(self, prefix="camera_head", dim_in=2048, trunk_depth=4, num_heads=16):
        super().__init__()
        self.target_dim = 9
        self.trans_act = "linear"
        self.quat_act = "linear"
        self.fl_act = "relu"
        self.trunk_depth = trunk_depth
        self.add_module("trunk", WeightModuleList([BlockWeights(f"{prefix}.trunk.{i}", dim_in, num_heads=num_heads, init_values=0.01) for i in range(trunk_depth)]))
        self.register_parameter("token_norm", _norm(dim_in, f"{prefix}.token_norm"))
        self.register_parameter("trunk_norm", _norm(dim_in, f"{prefix}.trunk_norm"))
        self.register_parameter("empty_pose_tokens", _tensor(f"{prefix}.empty_pose_tokens", (1, 1, self.target_dim)))
        self.add_module("embed_pose", _linear(f"{prefix}.embed_pose", self.target_dim, dim_in))
        self.add_module("poseLN_modulation", _linear(f"{prefix}.poseLN_modulation.1", dim_in, 3 * dim_in))
        self.register_parameter("adaln_norm", _norm(dim_in, eps=1e-6))
        self.add_module("pose_branch", MlpWeights(f"{prefix}.pose_branch", dim_in, hidden_features=dim_in // 2, out_features=self.target_dim))


class TransposeConvWeights(WeightModule):
    """Checkpoint tensors for the DPT resize convolution."""

    def __init__(self, prefix, channels, stride):
        super().__init__()
        self.stride = stride
        self.register_parameter("weight", _tensor(f"{prefix}.weight", (channels, channels, stride, stride)))
        self.register_parameter("bias", _tensor(f"{prefix}.bias", (channels,)))


class ResidualConvUnitWeights(WeightModule):
    def __init__(self, prefix, features=256):
        super().__init__()
        self.add_module("conv1", _conv(f"{prefix}.conv1", features, features, 3, padding=1))
        self.add_module("conv2", _conv(f"{prefix}.conv2", features, features, 3, padding=1))
        self.activation = nn.ReLU(inplace=True)


class FeatureFusionBlockWeights(WeightModule):
    def __init__(self, prefix, has_residual=True, features=256):
        super().__init__()
        self.align_corners = True
        self.has_residual = has_residual
        self.add_module("out_conv", _conv(f"{prefix}.out_conv", features, features))
        if has_residual:
            self.add_module("resConfUnit1", ResidualConvUnitWeights(f"{prefix}.resConfUnit1", features))
        self.add_module("resConfUnit2", ResidualConvUnitWeights(f"{prefix}.resConfUnit2", features))


class DPTHeadWeights(WeightModule):
    """Multi-scale features decoded into dense predictions."""

    def __init__(self, prefix, dim_in=2048, patch_size=14, output_dim=4, activation="inv_log", conf_activation="expp1", features=256, feature_only=False):
        super().__init__()
        self.patch_size = patch_size
        self.activation = activation
        self.conf_activation = conf_activation
        self.feature_only = feature_only
        self.pos_embed = not feature_only
        self.down_ratio = 2 if feature_only else 1
        self.intermediate_layer_idx = [4, 11, 17, 23]
        channels = (256, 512, 1024, 1024)
        self.register_parameter("norm", _norm(dim_in, f"{prefix}.norm"))
        self.add_module("projects", WeightModuleList([_conv(f"{prefix}.projects.{i}", dim_in, channel) for i, channel in enumerate(channels)]))
        self.add_module(
            "resize_layers",
            WeightModuleList(
                [
                    TransposeConvWeights(f"{prefix}.resize_layers.0", channels[0], stride=4),
                    TransposeConvWeights(f"{prefix}.resize_layers.1", channels[1], stride=2),
                    None,
                    _conv(f"{prefix}.resize_layers.3", channels[3], channels[3], 3, stride=2, padding=1),
                ]
            ),
        )
        scratch = WeightModule()
        for i in range(1, 5):
            scratch.add_module(f"layer{i}_rn", _conv(f"{prefix}.scratch.layer{i}_rn", channels[i - 1], features, 3, padding=1, bias=False))
            scratch.add_module(f"refinenet{i}", FeatureFusionBlockWeights(f"{prefix}.scratch.refinenet{i}", has_residual=i != 4, features=features))
        scratch.add_module("output_conv1", _conv(f"{prefix}.scratch.output_conv1", features, features if feature_only else features // 2, 3, padding=1))
        if not feature_only:
            scratch.add_module(
                "output_conv2", WeightModuleList([_conv(f"{prefix}.scratch.output_conv2.0", features // 2, 32, 3, padding=1), _conv(f"{prefix}.scratch.output_conv2.2", 32, output_dim)])
            )
        self.add_module("scratch", scratch)


class TrackingAttentionWeights(WeightModule):
    """Packed PyTorch MHA tensors; preserve the source attention execution path."""

    def __init__(self, prefix):
        super().__init__()
        self.register_parameter("in_proj_weight", _tensor(f"{prefix}.in_proj_weight", (1152, 384)))
        self.register_parameter("in_proj_bias", _tensor(f"{prefix}.in_proj_bias", (1152,)))
        self.add_module("out_proj", _linear(f"{prefix}.out_proj", 384, 384, backend="torch-linear-autocast"))
        self.add_module("attention", ATTN_WEIGHT_REGISTER["torch_mha"](embed_dim=384, num_heads=8))


class TrackingBlockWeights(WeightModule):
    def __init__(self, prefix, cross=False):
        super().__init__()
        self.register_parameter("norm1", _norm(384, f"{prefix}.norm1"))
        self.register_parameter("norm2", _norm(384, f"{prefix}.norm2"))
        if cross:
            self.register_parameter("norm_context", _norm(384, f"{prefix}.norm_context"))
        self.add_module("attention", TrackingAttentionWeights(f"{prefix}.{'cross_attn' if cross else 'attn'}"))
        self.add_module("mlp", MlpWeights(f"{prefix}.mlp", 384, 1536, backend="torch-linear-autocast"))


class TrackingUpdateWeights(WeightModule):
    def __init__(self, prefix):
        super().__init__()
        self.num_virtual_tracks = 64
        self.register_parameter("input_norm", _norm(388, f"{prefix}.input_norm"))
        self.register_parameter("output_norm", _norm(384, f"{prefix}.output_norm"))
        self.add_module("input_transform", _linear(f"{prefix}.input_transform", 388, 384, backend="torch-linear-autocast"))
        self.add_module("flow_head", _linear(f"{prefix}.flow_head", 384, 130, backend="torch-linear-autocast"))
        self.register_parameter("virual_tracks", _tensor(f"{prefix}.virual_tracks", (1, 64, 1, 384)))
        for name in ("time_blocks", "space_virtual_blocks", "space_point2virtual_blocks", "space_virtual2point_blocks"):
            self.add_module(name, WeightModuleList([TrackingBlockWeights(f"{prefix}.{name}.{i}", cross="2" in name) for i in range(6)]))


class TrackerWeights(WeightModule):
    def __init__(self, prefix):
        super().__init__()
        self.stride, self.latent_dim, self.corr_levels, self.corr_radius = 2, 128, 7, 4
        self.flows_emb_dim, self.max_scale, self.transformer_dim = 64, 518, 388
        self.add_module("corr_mlp", MlpWeights(f"{prefix}.corr_mlp", 567, 384, 128, backend="torch-linear-autocast"))
        self.register_parameter("query_ref_token", _tensor(f"{prefix}.query_ref_token", (1, 2, 388)))
        self.add_module("updateformer", TrackingUpdateWeights(f"{prefix}.updateformer"))
        self.register_parameter("fmap_norm", _norm(128, f"{prefix}.fmap_norm"))
        for name in ("ffeat_norm.weight", "ffeat_norm.bias"):
            self.register_parameter(name.replace(".", "_"), _tensor(f"{prefix}.{name}", (128,)))
        for name, dim in (("ffeat_updater", 128), ("vis_predictor", 1), ("conf_predictor", 1)):
            self.add_module(name, _linear(f"{prefix}.{name}.0", 128, dim, backend="torch-linear-autocast"))


class TrackHeadWeights(WeightModule):
    def __init__(self):
        super().__init__()
        self.add_module("feature_extractor", DPTHeadWeights("track_head.feature_extractor", features=128, feature_only=True))
        self.add_module("tracker", TrackerWeights("track_head.tracker"))


class VGGTWeights(WeightModule):
    """Registered operators and checkpoint tensors for VGGT-1B."""

    def __init__(self, img_size=518, patch_size=14, embed_dim=1024):
        super().__init__()
        self.add_module("aggregator", AggregatorWeights(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim))
        self.add_module("camera_head", CameraHeadWeights(dim_in=2 * embed_dim))
        self.add_module("point_head", DPTHeadWeights("point_head", dim_in=2 * embed_dim, activation="inv_log"))
        self.add_module("depth_head", DPTHeadWeights("depth_head", dim_in=2 * embed_dim, output_dim=2, activation="exp"))
        self.add_module("track_head", TrackHeadWeights())

    def load(self, weight_dict):
        expected = {}
        for _, op in self.named_weight_leaves():
            for attr in ("weight_name", "bias_name", "tensor_name"):
                name = getattr(op, attr, None)
                if name is not None:
                    expected[name] = getattr(op, attr.replace("_name", "_shape"))
        missing, unexpected = expected.keys() - weight_dict.keys(), weight_dict.keys() - expected.keys()
        if missing or unexpected:
            raise ValueError(f"VGGT checkpoint keys differ: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        for name, shape in expected.items():
            if tuple(weight_dict[name].shape) != shape:
                raise ValueError(f"VGGT checkpoint shape differs for {name}: expected {shape}, got {tuple(weight_dict[name].shape)}")
        super().load(weight_dict)
