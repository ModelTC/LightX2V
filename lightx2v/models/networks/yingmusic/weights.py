"""Registered autocast-aware operators and heterogeneous block staging."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from lightx2v.common.modules.weight_module import WeightModule
from lightx2v.models.networks.seedvc.weights import BlockOffload, SeedVCAttention
from lightx2v.utils.envs import GET_SENSITIVE_DTYPE
from lightx2v.utils.registry_factory import MM_WEIGHT_REGISTER, RMS_WEIGHT_REGISTER


@MM_WEIGHT_REGISTER("yingmusic_linear")
class Linear:
    def __init__(self, weight, bias=None, group=None, row_parallel=False):
        self.weight, self.bias = weight, bias
        self.group, self.row_parallel = group, row_parallel

    def apply(self, x):
        # F.linear honors upstream autocast. The default out= GEMM does not.
        result = F.linear(x, self.weight, None if self.row_parallel else self.bias)
        if self.row_parallel:
            dist.all_reduce(result, group=self.group)
            if self.bias is not None:
                result = result + self.bias.to(result.dtype)
        return result


def linear(name, state, device, size=1, rank=0, split=None, group=None):
    weight, bias = state[name + ".weight"], state.get(name + ".bias", None)
    if size > 1 and split:
        weight = weight.chunk(size, dim=0 if split == "col" else 1)[rank].contiguous()
        if bias is not None and split == "col":
            bias = bias.chunk(size)[rank].contiguous()
    return MM_WEIGHT_REGISTER["yingmusic_linear"](weight.to(device), None if bias is None else bias.to(device), group, size > 1 and split == "row")


@RMS_WEIGHT_REGISTER("yingmusic_rms")
class RMS:
    def __init__(self, weight, eps=1e-5):
        self.weight, self.eps = weight, eps
        self.compute_dtype = GET_SENSITIVE_DTYPE()

    def apply(self, x):
        value = x.to(self.compute_dtype)
        value = value * torch.rsqrt((value * value).mean(-1, keepdim=True) + self.eps)
        return value.to(x.dtype) * self.weight


class YingMusicBlock(WeightModule):
    def __init__(self, index, state, config, device, size=1, rank=0, group=None):
        super().__init__()
        p = f"transformer.layers.{index}."
        q, k, v = state[p + "attention.wqkv.weight"].chunk(3)
        local = state | {p + "attention." + k + ".weight": v for k, v in zip(("q", "k", "v"), (q, k, v), strict=True)}
        for name, suffix, split in [
            ("q", "attention.q", "col"),
            ("k", "attention.k", "col"),
            ("v", "attention.v", "col"),
            ("o", "attention.wo", "row"),
            ("gate", "feed_forward.w1", "col"),
            ("up", "feed_forward.w3", "col"),
            ("down", "feed_forward.w2", "row"),
            ("attention_adapt", "attention_norm.project_layer", None),
            ("ffn_adapt", "ffn_norm.project_layer", None),
        ]:
            self.add_module(name, linear(p + suffix, local, device, size, rank, split, group))
        for name in ("attention_norm", "ffn_norm"):
            self.add_module(name, RMS(state[p + name + ".norm.weight"].to(device)))
        self.has_skip = index > config["depth"] // 2
        if self.has_skip:
            self.add_module("skip", linear(p + "skip_in_linear", state, device))
        self.heads, self.head_dim = config["num_heads"] // size, config["hidden_dim"] // config["num_heads"]
        self.time_as_token = False
        self.attention = SeedVCAttention()

    def tensor_owners(self):
        for module in self._modules.values():
            for name in ("weight", "bias"):
                value = getattr(module, name, None)
                if value is not None:
                    yield module, name, value


class YingMusicOffload:
    """Two slots per block family; skip projections only exist in receiving blocks."""

    def __init__(self, blocks, make, device):
        self.families = []
        for indices in ([i for i, b in enumerate(blocks) if not b.has_skip], [i for i, b in enumerate(blocks) if b.has_skip]):
            self.families.append((indices, BlockOffload([blocks[i] for i in indices], lambda i=indices[0]: make(i, device), device)))

    def iterate(self):
        for indices, family in self.families:
            for local, block in family.iterate():
                yield indices[local], block

    @property
    def transfer_count(self):
        return sum(f.transfer_count for _, f in self.families)

    @property
    def transfer_bytes(self):
        return sum(f.transfer_bytes for _, f in self.families)

    def close(self):
        for _, family in self.families:
            family.close()
        self.families.clear()
