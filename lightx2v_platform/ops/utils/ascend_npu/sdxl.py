"""SDXL base block specializations for Ascend 910B2C."""

import torch.nn.functional as F


class SDXLZeroCFGBlockOps:
    """Request-local SDXL cross attention for CFG ordered as [zero, text]."""

    def __init__(self):
        self.projections = {}
        self.ff_views = {}

    def project_geglu(self, w, block, x):
        # Split output rows before the GEMM. Both BF16 outputs are dense, avoiding
        # two strided activation slices and retaining BF16 rounding after GELU.
        if block not in self.ff_views:
            p = block + ".ff.net.0.proj"
            weight = w.tensors[p + ".weight"].chunk(2)
            bias = w.tensors[p + ".bias"].chunk(2) if p + ".bias" in w.tensors else (None, None)
            self.ff_views[block] = tuple(zip(weight, bias))
        value, gate = self.ff_views[block]
        y = w.norm(block + ".norm3").apply(x)
        return F.linear(y, *value) * F.gelu(F.linear(y, *gate))

    def cross_residual(self, attend, w, block, x, context, heads):
        p = block + ".attn2"
        if p not in self.projections:
            # Keep the 154-row GEMMs. Using 77 rows changes 910B2C rounding at width 640.
            self.projections[p] = tuple(w.linear(p + ".to_" + t)(context).reshape(2, 77, heads, -1)[1:] for t in ("k", "v"))
        norm = w.norm(block + ".norm2")
        y = getattr(norm, "apply_cfg_positive", norm.apply)(x[1:])
        positive = attend(w, p, y, context[1:], heads, self.projections)
        # V(0) = 0, so the negative branch contributes only the output bias.
        # x is the fresh result of the preceding self-attention residual add.
        bias = w.tensors.get(p + ".to_out.0.bias")
        if bias is not None:
            x[:1].add_(bias)
        x[1:].add_(positive)
        return x
