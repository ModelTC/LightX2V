from types import MethodType

from diffusers.models.normalization import AdaLayerNormZero, AdaLayerNormZeroSingle

from ..normalization import adaptive_norm


def _double_norm(self, x, timestep=None, class_labels=None, hidden_dtype=None, emb=None):
    if not self.training or self.emb is not None:
        return AdaLayerNormZero.forward(self, x, timestep, class_labels, hidden_dtype, emb)
    shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = self.linear(self.silu(emb)).chunk(6, dim=1)
    return adaptive_norm(self.norm, x, scale, shift), gate, mlp_shift, mlp_scale, mlp_gate


def _single_norm(self, x, emb=None):
    if not self.training:
        return AdaLayerNormZeroSingle.forward(self, x, emb)
    shift, scale, gate = self.linear(self.silu(emb)).chunk(3, dim=1)
    return adaptive_norm(self.norm, x, scale, shift), gate


def configure(transformer, features):
    if "adaptive_layer_norm" not in features:
        return
    for norm in transformer.modules():
        if type(norm) is AdaLayerNormZero:
            norm.forward = MethodType(_double_norm, norm)
        elif type(norm) is AdaLayerNormZeroSingle:
            norm.forward = MethodType(_single_norm, norm)
