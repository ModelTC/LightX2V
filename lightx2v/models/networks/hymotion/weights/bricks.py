# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.
from functools import partial

from torch import nn

ACTIVATIONS = {"gelu": nn.GELU, "gelu_tanh": partial(nn.GELU, approximate="tanh"), "relu": nn.ReLU, "silu": nn.SiLU}
QK_NORMS = {"layer": nn.LayerNorm, "rms": nn.RMSNorm, "none": nn.Identity, None: nn.Identity}
