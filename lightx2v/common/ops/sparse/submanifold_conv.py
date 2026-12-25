import math

import torch
from torch import nn

from .neighbor_map import cpu_hash_neighbors
from .plan import active_plan


def _triple(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value,) * 3


class SparseConv3d(nn.Module):
    """Stride-one submanifold convolution, with [out, kx, ky, kz, in] weights."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None, neighbor_map=cpu_hash_neighbors):
        super().__init__()
        if _triple(stride) != (1, 1, 1) or padding not in (None, 0, (0, 0, 0)):
            raise ValueError("SparseConv3d supports stride=1 and padding=0 only")
        self.kernel_size = _triple(kernel_size)
        self.dilation = _triple(dilation)
        self.out_channels = out_channels
        self.neighbor_map = neighbor_map
        self.backend = "torch"
        self.weight = nn.Parameter(torch.empty(out_channels, *self.kernel_size, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(in_channels * math.prod(self.kernel_size))
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        if self.backend == "flex_gemm":
            from lightx2v_platform.ops.sparse.nvidia import submanifold_conv3d

            return submanifold_conv3d(self, x)
        features = x.feats.to(self.weight.dtype)
        output = features.new_zeros((features.shape[0], self.out_channels))
        from lightx2v_platform.ops.sparse import get_submanifold_override

        plan = active_plan.get()
        if plan is not None and self.kernel_size == (3, 3, 3) and self.dilation == (1, 1, 1):
            result = plan.conv(self, x, features, output)
            if result is not None:
                return result

        override = get_submanifold_override()
        if override is not None:
            return override(self, x, features, output)

        if self.backend == "torch_cached":
            cache_key = ("torch_cached_neighbor_map", self.kernel_size, self.dilation, self.neighbor_map)
            cached = x.get_spatial_cache(cache_key)
            if cached is None:
                neighbors = self.neighbor_map(x.coords.to(features.device), self.kernel_size, self.dilation)
                cached = []
                for offset, indices in neighbors:
                    indices = indices.to(features.device)
                    valid = indices >= 0
                    if valid.any():
                        cached.append((offset, indices.clamp_min(0), valid))
                x.register_spatial_cache(cache_key, cached)
            for (kx, ky, kz), indices, valid in cached:
                gathered = features.index_select(0, indices)
                contribution = gathered @ self.weight[:, kx, ky, kz, :].transpose(0, 1)
                contribution.mul_(valid.to(device=features.device, dtype=contribution.dtype).unsqueeze(1))
                output.add_(contribution)
        else:
            neighbors = self.neighbor_map(x.coords.to(features.device), self.kernel_size, self.dilation)
            for (kx, ky, kz), indices in neighbors:
                valid = indices >= 0
                if not valid.any():
                    continue
                indices = indices.clamp_min(0).to(features.device)
                gathered = features.index_select(0, indices)
                contribution = gathered @ self.weight[:, kx, ky, kz, :].transpose(0, 1)
                contribution.mul_(valid.to(device=features.device, dtype=contribution.dtype).unsqueeze(1))
                output.add_(contribution)
        if self.bias is not None:
            output.add_(self.bias)
        return x.replace(output)
