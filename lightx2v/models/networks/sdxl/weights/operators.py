"""Shape/dtype bindings for existing registered LightX2V operators.

Preserve checkpoint precision independently of the global DTYPE setting.
"""

from lightx2v.utils.registry_factory import MM_WEIGHT_REGISTER


class Linear:
    def __init__(self, weight, bias=None):
        self.weight = weight
        self.op = MM_WEIGHT_REGISTER["Default"]("weight", "bias" if bias is not None else None)
        self.op.load({"weight": weight, "bias": bias})
        self.unbiased = self.op
        if bias is not None:
            self.unbiased = MM_WEIGHT_REGISTER["Default"]("weight")
            self.unbiased.load({"weight": weight})

    def __call__(self, x):
        shape = x.shape[:-1]
        x = x.to(self.weight.dtype)
        op = self.op
        # Match F.linear: a strided UNet/VAE projection adds bias after the GEMM.
        strided = x.ndim > 2 and not x.is_contiguous()
        matrix = self.unbiased if strided else op
        y = matrix.apply(x.reshape(-1, x.shape[-1])).reshape(*shape, self.weight.shape[0])
        if strided and op.bias is not None:
            y = y + op.bias
        return y
