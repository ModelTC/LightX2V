# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.

from torch import nn

from lightx2v.models.networks.worldmirror.models.layers.mlp import Mlp

from .bricks import get_activation_layer
from .modulate_layers import ModulateDiT


class MLP(nn.Module):
    """Map released checkpoint dimensions to the existing two-layer MLP."""

    def __init__(self, in_dim: int, feat_dim: int, out_dim: int | None = None, act_type: str = "gelu", bias: bool = True, drop: float = 0.0):
        super().__init__()
        layers = Mlp(in_features=in_dim, hidden_features=feat_dim, out_features=out_dim, act_layer=get_activation_layer(act_type), bias=bias, drop=drop)
        for name, layer in layers.named_children():
            self.add_module(name, layer)


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, feat_dim: int, num_layers: int, act_type: str = "silu") -> None:
        super().__init__()
        self.in_dim = in_dim
        self.feat_dim = feat_dim
        linears = []
        linears.append(nn.Linear(in_features=in_dim, out_features=self.feat_dim))
        for i in range(num_layers - 1):
            linears.append(get_activation_layer(act_type)())
            linears.append(nn.Linear(self.feat_dim, self.feat_dim))
        self.linears = nn.ModuleList(linears)


class FinalLayer(nn.Module):
    def __init__(self, feat_dim: int, out_dim: int, act_type: str = "gelu", zero_init=False, **kwargs):
        super().__init__()
        self.norm_final = nn.LayerNorm(feat_dim, elementwise_affine=False, eps=1e-06)
        self.adaLN_modulation = ModulateDiT(feat_dim, factor=2, act_type=act_type)
        self.linear = nn.Linear(feat_dim, out_dim, bias=True)
        if zero_init:
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)


class TimestepEmbeddingEncoder(nn.Module):
    def __init__(self, embedding_dim: int, feat_dim: int, act_type: str = "silu", time_factor: float = 1.0) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.feat_dim = feat_dim
        self.time_factor = time_factor
        blocks = [nn.Linear(embedding_dim, self.feat_dim), get_activation_layer(act_type)(), nn.Linear(self.feat_dim, self.feat_dim)]
        self.blocks = nn.ModuleList(blocks)
