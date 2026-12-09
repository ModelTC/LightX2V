"""Structured checkpoint configuration and weight-module construction."""

import importlib
from dataclasses import dataclass

from omegaconf import OmegaConf
from torch import nn


class BaseModule(nn.Module):
    @dataclass
    class Config:
        pass

    def __init__(self, cfg):
        super().__init__()
        self.cfg = OmegaConf.merge(OmegaConf.structured(self.Config), cfg)
        self.configure()

    def configure(self):
        raise NotImplementedError


def find_class(name):
    module, cls = name.rsplit(".", 1)
    return getattr(importlib.import_module(module), cls)


ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}
