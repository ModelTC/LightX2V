# Source port; attribution and licensing: see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from dataclasses import dataclass, field

from torch import nn

from .config import ACTIVATIONS, BaseModule


class PixelShuffleUpsampleNetwork(BaseModule):
    @dataclass
    class Config(BaseModule.Config):
        in_channels: int = 1024
        out_channels: int = 40
        scale_factor: int = 4
        conv_layers: int = 4
        conv_kernel_size: int = 3

    cfg: Config

    def configure(self) -> None:
        layers = []
        output_channels = self.cfg.out_channels * self.cfg.scale_factor**2
        in_channels = self.cfg.in_channels
        for i in range(self.cfg.conv_layers):
            cur_out_channels = in_channels if i != self.cfg.conv_layers - 1 else output_channels
            layers.append(nn.Conv2d(in_channels, cur_out_channels, self.cfg.conv_kernel_size, padding=(self.cfg.conv_kernel_size - 1) // 2))
            if i != self.cfg.conv_layers - 1:
                layers.append(nn.ReLU(inplace=True))
        layers.append(nn.PixelShuffle(self.cfg.scale_factor))
        self.upsample = nn.Sequential(*layers)


@dataclass
class HeadSpec:
    name: str
    out_channels: int
    n_hidden_layers: int
    output_activation: str | None = None
    out_bias: float = 0.0


class MaterialMLP(BaseModule):
    @dataclass
    class Config(BaseModule.Config):
        in_channels: int = 120
        n_neurons: int = 64
        activation: str = "silu"
        heads: list[HeadSpec] = field(default_factory=list)

    cfg: Config

    def configure(self) -> None:
        assert len(self.cfg.heads) > 0
        heads = {}
        for head in self.cfg.heads:
            head_layers = []
            for i in range(head.n_hidden_layers):
                head_layers += [nn.Linear(self.cfg.in_channels if i == 0 else self.cfg.n_neurons, self.cfg.n_neurons), ACTIVATIONS[self.cfg.activation](inplace=True)]
            head_layers += [nn.Linear(self.cfg.n_neurons, head.out_channels)]
            heads[head.name] = nn.Sequential(*head_layers)
        self.heads = nn.ModuleDict(heads)
