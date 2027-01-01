"""Structured checkpoint configuration and weight-module construction."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from omegaconf import OmegaConf
from torch import nn


class BaseModule(nn.Module, ABC):
    @dataclass
    class Config:
        pass

    def __init__(self, cfg):
        super().__init__()
        self.cfg = OmegaConf.merge(OmegaConf.structured(self.Config), cfg)
        self.configure()

    @abstractmethod
    def configure(self):
        pass


ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}
