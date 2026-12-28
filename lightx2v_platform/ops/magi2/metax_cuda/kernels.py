# SPDX-License-Identifier: Apache-2.0
"""C500 expert dispatch and BF16 grouped projections for MAGI-2."""

from __future__ import annotations

import math
import os
from contextvars import ContextVar

import torch
import torch.nn.functional as F

use_mctlass = ContextVar("magi2_use_mctlass", default=False)
_mesh_groups = {}


def register_mesh_exchange(mesh, ep_group):
    from lightx2v.models.networks.magi2.kernels import register_process_group

    from .parallel import ep_mesh_groups

    row, col = ep_mesh_groups(mesh, ep_group)
    # A flat EP runner can use the same world group in this process.
    key = register_process_group(ep_group, transport=f"mesh:{id(row)}:{id(col)}")
    _mesh_groups[key] = row, col
    return key


def get_ep_exchange(group_key):
    groups = _mesh_groups.get(group_key)
    if groups is None:
        return None

    from .parallel import start_mesh_exchange

    def start_exchange(send, group, scheme, *, target=None):
        if scheme:
            raise ValueError("Two-stage EP requires unquantized communication")
        return start_mesh_exchange(send, *groups, target=target)

    return start_exchange


def get_gate_bf16x3(gate_fp32: torch.Tensor) -> torch.Tensor:
    # Both C500 implementations route directly in FP32.
    return gate_fp32


def validate_metax_moe_inputs(tokens: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, top_k: int, score_func: str, num_heads: int, num_experts: int) -> None:
    """Check the local MAGI-2 expert shard before dispatching to MCTlass."""
    # The grouped GEMMs consume the weights directly, without casting, copying or repacking them.
    if not tokens.is_cuda or w13.device != tokens.device or w2.device != tokens.device:
        raise ValueError("metax_mctlass_moe requires tokens, W13 and W2 on the same CUDA device")
    if not (tokens.dtype == w13.dtype == w2.dtype == torch.bfloat16):
        raise ValueError("metax_mctlass_moe requires BF16 tokens, W13 and W2")
    if not w13.is_contiguous() or not w2.is_contiguous():
        raise ValueError("metax_mctlass_moe requires contiguous W13 and W2 weights")

    # The MetaX router uses sigmoid scores and processes only head zero of each EP shard.
    if score_func != "sigmoid" or num_heads != 1:
        raise ValueError(f"metax_mctlass_moe requires sigmoid routing and one local head, got {score_func=} and {num_heads=}")
    # Limit this path to the validated MAGI-2 layout. Each of the 16 MoE heads owns 8192 / 16 channels.
    if num_experts != 256 or top_k != 8:
        raise ValueError(f"metax_mctlass_moe requires 256 experts and top_k=8, got {num_experts=} and {top_k=}")
    if tokens.shape[1:] != (1, 512):
        raise ValueError(f"metax_mctlass_moe expects tokens shaped [T, 1, 512], got {tuple(tokens.shape)}")
    # W13 interleaves two 2048-wide Gate/Up projections. W2 maps the SwiGLU result back to 512 channels.
    if w13.shape != (num_experts, 4096, 512) or w2.shape != (num_experts, 512, 2048):
        raise ValueError(f"metax_mctlass_moe expects W13 [256, 4096, 512] and W2 [256, 512, 2048], got {tuple(w13.shape)} and {tuple(w2.shape)}")


def metax_moe_chunk_size(w13: torch.Tensor, top_k: int) -> int:
    """Budget the unfused Gate/Up tensor [tokens, top_k, 2 * intermediate_size]."""
    bytes_per_token = top_k * w13.shape[1] * w13.element_size()
    try:
        max_bytes = float(os.environ.get("MAGI2_MOE_MAX_H_GB", "0.5")) * (1024**3)
    except ValueError as exc:
        raise ValueError("MAGI2_MOE_MAX_H_GB must be a number in GiB") from exc
    if not math.isfinite(max_bytes) or max_bytes < bytes_per_token:
        raise ValueError(f"MAGI2_MOE_MAX_H_GB must be finite and fit at least one Gate/Up row ({bytes_per_token} bytes)")
    return int(max_bytes) // bytes_per_token


def _route_chunk(tokens, gate, expert_bias, top_k, route_scale, route_norm, num_experts):
    # C500 uses different FP32 BMM kernels for short tails. Only real rows enter top-k.
    rows = tokens.shape[0]
    inputs = tokens.float().transpose(0, 1)
    if rows < 256:
        inputs = F.pad(inputs, (0, 0, 0, 256 - rows))
    logits = torch.bmm(inputs, gate.view(1, num_experts, -1).transpose(1, 2).float())[:, :rows]
    scores = logits.sigmoid()
    ids = (scores + expert_bias.view(1, 1, num_experts)).topk(top_k, sorted=False).indices
    weights = scores.gather(-1, ids)
    if route_norm and top_k > 1:
        weights = F.normalize(weights, p=1, dim=-1)
    return ids, weights * route_scale


def _run_metax_mctlass_moe(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
) -> torch.Tensor:
    from lightx2v.models.networks.magi2.kernels import swiglu7_interleaved
    from lightx2v_platform.registry_factory import PLATFORM_FUSED_MOE_REGISTER

    if "metax_mctlass_moe" not in PLATFORM_FUSED_MOE_REGISTER:
        raise RuntimeError("MAGI-2 metax_mctlass_moe requires PLATFORM=metax_cuda")
    num_experts = w13.shape[0]
    gemm = PLATFORM_FUSED_MOE_REGISTER["metax_mctlass_moe"].get_grouped_gemm(tokens.device, num_experts)
    out = torch.empty_like(tokens)
    chunk_size = metax_moe_chunk_size(w13, top_k)
    for start in range(0, tokens.shape[0], chunk_size):
        chunk = tokens[start : start + chunk_size].contiguous()
        ids, weights = _route_chunk(chunk, gate, expert_bias, top_k, route_scale, route_norm, num_experts)
        # Apply routing weights after the second BF16 GEMM to preserve MAGI-2's original FP32 weighted sum over the top-k experts.
        y = gemm.run_experts(chunk[:, 0], ids[0].int(), weights[0], w13, w2, activation=swiglu7_interleaved, mul_routed_weight=False)
        out[start : start + chunk_size, 0] = (y.float() * weights[0].unsqueeze(-1)).sum(dim=1)
        del y
    return out


def magi2_mh_moe_ranked_op(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    activation_qmax: float | None = None,
    reference_precision: bool = False,
) -> torch.Tensor:
    if reference_precision or w13_scale is not None or w2_scale is not None or w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise ValueError("MAGI-2 on MetaX requires unquantized BF16 experts")
    if not use_mctlass.get():
        from lightx2v.models.networks.magi2.kernels import _mh_moe_torch_fallback

        return _mh_moe_torch_fallback(tokens, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts)
    validate_metax_moe_inputs(tokens, w13, w2, top_k, score_func, num_heads, num_experts)
    return _run_metax_mctlass_moe(tokens, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm)
