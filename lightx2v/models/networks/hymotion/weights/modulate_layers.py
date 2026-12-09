# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.

from torch import nn

from .bricks import get_activation_layer


class ModulateDiT(nn.Module):
    def __init__(self, feat_dim: int, factor: int, act_type: str = "silu"):
        super().__init__()
        self.act = get_activation_layer(act_type)()
        self.linear = nn.Linear(feat_dim, factor * feat_dim, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
