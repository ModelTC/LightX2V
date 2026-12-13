# Source port; attribution and licensing: see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from dataclasses import dataclass, field

from torch import nn

from .config import ACTIVATIONS, BaseModule


@dataclass
class HeadSpec:
    name: str
    out_channels: int
    n_hidden_layers: int
    output_activation: str | None = None
    output_bias: float = 0.0
    add_to_decoder_features: bool = False
    shape: list[int] | None = None


class ClipBasedHeadEstimator(BaseModule):
    @dataclass
    class Config(BaseModule.Config):
        model: str = "ViT-B-32"
        pretrain: str = "laion2b_s34b_b79k"
        distribution: str = "beta"
        distribution_eval: str = "mode"
        activation: str = "relu"
        hidden_features: int = 512
        heads: list[HeadSpec] = field(default_factory=list)

    cfg: Config

    def configure(self):
        self.visual_weights = None
        assert len(self.cfg.heads) > 0
        heads = {}
        for head in self.cfg.heads:
            head_layers = []
            for i in range(head.n_hidden_layers):
                head_layers += [nn.Linear(self.cfg.hidden_features, self.cfg.hidden_features), ACTIVATIONS[self.cfg.activation](inplace=True)]
            head_layers = [nn.Sequential(*head_layers)]
            head_layers += [
                nn.Sequential(nn.Linear(self.cfg.hidden_features, self.cfg.hidden_features), ACTIVATIONS[self.cfg.activation](inplace=True), nn.Linear(self.cfg.hidden_features, 1)) for _ in range(2)
            ]
            heads[head.name] = nn.ModuleList(head_layers)
        self.heads = nn.ModuleDict(heads)
