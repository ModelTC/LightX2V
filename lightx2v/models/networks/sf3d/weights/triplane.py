# Source port; attribution and licensing: see LICENSE.md and THIRD_PARTY_LICENSES.txt.
import math
from dataclasses import dataclass

import torch
from torch import nn

from .config import BaseModule


class TriplaneLearnablePositionalEmbedding(BaseModule):
    @dataclass
    class Config(BaseModule.Config):
        plane_size: int = 96
        num_channels: int = 1024

    cfg: Config

    def configure(self) -> None:
        self.embeddings = nn.Parameter(torch.randn((3, self.cfg.num_channels, self.cfg.plane_size, self.cfg.plane_size), dtype=torch.float32) * 1 / math.sqrt(self.cfg.num_channels))
