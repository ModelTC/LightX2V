# SPDX-License-Identifier: Apache-2.0
"""Pack only the local routed experts for BR166M grouped BF16 matmuls."""

import torch

from lightx2v.models.networks.magi2.checkpoint_io import _interleave_expert_gate_up


def quantize_expert(name: str, tensor: torch.Tensor, *, interleaved: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"Expected unquantized MAGI-2 experts for {name}, got {tensor.dtype}")
    experts, out_dim, in_dim = tensor.shape
    weight = torch.empty((experts, in_dim, out_dim), dtype=torch.int8, device="cpu")
    scale = torch.empty((experts, 1, out_dim), dtype=torch.bfloat16, device="cpu")
    # Interleave per chunk so the full BF16 gate/up projection is never materialized.
    for start in range(0, experts, 64):
        rows = slice(start, start + 64)
        chunk = tensor[rows]
        if not interleaved and name.endswith(".w13_weight"):
            chunk = _interleave_expert_gate_up(chunk)
        values = chunk.float()
        scales = (values.abs().amax(dim=-1, keepdim=True) / 127).clamp_min_(1e-8)
        quantized = (values / scales).round_().clamp_(-127, 127).to(torch.int8)
        weight[rows].copy_(quantized.transpose(1, 2))
        scale[rows].copy_(scales.transpose(1, 2))
    return weight, scale


class BirenCheckpoint:
    """Consume EP-sharded experts before the common loader interleaves BF16 weights."""

    def prepare(self, units, unit_names, ep_suffixes, stack):
        return None

    def pack(self, index, raw):
        packed = {}
        for name in list(raw):
            if name.endswith((".moe_mlp.experts.w13_weight", ".moe_mlp.experts.w2")):
                packed[name], packed[name + "_scale"] = quantize_expert(name, raw.pop(name))
        return packed


def prepare_text_encoder(lm):
    """Keep Qwen's unsupported 5D gated-delta products and triangular solve on CPU."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    # Transformers versions use either a module-level helper or a per-layer callable.
    if not hasattr(qwen, "_biren_orig_gdn"):
        original = qwen.torch_chunk_gated_delta_rule
        qwen._biren_orig_gdn = original

        def cpu_gdn(*args, **kwargs):
            device = next((v.device for v in (*args, *kwargs.values()) if isinstance(v, torch.Tensor) and v.device.type == "supa"), None)
            if device is None:
                return original(*args, **kwargs)
            cpu_args = tuple(v.cpu() if isinstance(v, torch.Tensor) else v for v in args)
            cpu_kwargs = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}
            out, state = original(*cpu_args, **cpu_kwargs)
            return out.to(device), state.to(device) if isinstance(state, torch.Tensor) else state

        qwen.torch_chunk_gated_delta_rule = cpu_gdn
    for layer in lm.modules():
        if hasattr(layer, "chunk_gated_delta_rule"):
            layer.chunk_gated_delta_rule = qwen.torch_chunk_gated_delta_rule
