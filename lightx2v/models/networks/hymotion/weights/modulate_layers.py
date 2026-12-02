# Source port; attribution and licensing: see LICENSE.txt in the model directory.

from torch import Tensor, nn

from .bricks import get_activation_layer


class ModulateDiT(nn.Module):
    def __init__(self, feat_dim: int, factor: int, act_type: str = "silu"):
        super().__init__()
        self.act = get_activation_layer(act_type)()
        self.linear = nn.Linear(feat_dim, factor * feat_dim, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: Tensor) -> Tensor:
        from lightx2v.models.networks.hymotion.infer.modulate_layers import ModulateDiT_forward

        return ModulateDiT_forward(self, x)
