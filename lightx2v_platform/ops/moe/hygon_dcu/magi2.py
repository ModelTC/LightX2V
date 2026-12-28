# SPDX-License-Identifier: Apache-2.0
"""Bounded BF16 expert batches for the MAGI-2 MoE on Hygon DCUs."""

import os
from collections.abc import Callable

import torch
from loguru import logger

# At intermediate size 2048 the largest gate/up GEMM produces 64 MiB.
# Bound the weight gathers separately for many lightly loaded experts.
_MAX_ROWS = 8192
_MAX_EXPERTS = 16
_FUSED_ACT_STATUS: dict[tuple[torch.device, int], bool] = {}
_FUSED_COMBINE_STATUS: dict[torch.device, bool] = {}


def _checked_swiglu(x, reference, fused):
    """Check the first interleaved activation per device and width before trusting the DTK kernel."""
    key = (x.device, x.shape[-1])
    enabled = _FUSED_ACT_STATUS.get(key)
    if enabled is False:
        return reference(x)
    try:
        out = fused(x)
        if enabled is None:
            # Sample at most 128 rows. Both functions use adjacent gate/up pairs,
            # FP32 clamping and sigmoid, then round to BF16 before the down GEMM.
            if out.shape != (*x.shape[:-1], x.shape[-1] // 2) or out.dtype != x.dtype:
                raise ValueError("unexpected fused activation shape or dtype")
            rows = x.flatten(0, -2)
            stride = (rows.size(0) + 127) // 128
            expected = reference(rows[::stride])
            if not torch.allclose(out.flatten(0, -2)[::stride], expected, rtol=torch.finfo(x.dtype).eps, atol=0):
                raise ValueError("the fused output differs from the interleaved PyTorch activation")
            _FUSED_ACT_STATUS[key] = True
            logger.info("MAGI-2 using verified Triton expert SwiGLU on {} (width {})", *key)
        return out
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:
        _FUSED_ACT_STATUS[key] = False
        logger.warning("MAGI-2 using PyTorch expert SwiGLU on {} (width {}): {}", *key, exc)
        return reference(x)


def _plan(counts: list[int]):
    """Pack similarly sized experts together and map sorted routes to padded rows."""
    active = sorted((i for i, n in enumerate(counts) if n), key=lambda i: -counts[i])
    shifts = []
    total = 0
    for n in counts:
        shifts.append(-total)
        total += n

    batches = []
    packed = i = 0
    while i < len(active):
        expert = active[i]
        n = counts[expert]
        if n > _MAX_ROWS:
            # Consecutive tiles of a hot expert share one displacement.
            shifts[expert] += packed
            for start in range(0, n, _MAX_ROWS):
                height = min(_MAX_ROWS, n - start)
                batches.append((packed, height, [expert]))
                packed += height
            i += 1
            continue

        height = (n + 15) // 16 * 16 if n >= 128 else n
        end = i + 1
        limit = min(len(active), i + _MAX_EXPERTS, i + _MAX_ROWS // height)
        while end < limit and counts[active[end]] * 5 >= 4 * n:
            end += 1
        group = active[i:end]
        batches.append((packed, height, group))
        for expert in group:
            shifts[expert] += packed
            packed += height
        i = end
    return batches, shifts, packed


def _weights(weight: torch.Tensor, group: list[int]) -> torch.Tensor:
    if len(group) == 1:
        return weight.narrow(0, group[0], 1)
    # Device slices avoid a host-to-device index transfer for each group.
    return torch.cat([weight.narrow(0, i, 1) for i in group])


def _packed_layout(sorted_ids, counts):
    batches, shifts, length = _plan(counts)
    positions = sorted_ids.new_tensor(shifts).index_select(0, sorted_ids)
    positions.add_(torch.arange(sorted_ids.numel(), device=sorted_ids.device))
    return batches, positions, length


def _run_batches(packed, batches, w13, w2, activation, fused_activation):
    use_fused = fused_activation is not None and packed.is_cuda and packed.dtype == torch.bfloat16 and os.getenv("MAGI2_FUSED_ACT") == "1"
    for offset, height, group in batches:
        rows = packed.narrow(0, offset, height * len(group)).view(len(group), height, -1)
        gate_up = torch.bmm(rows, _weights(w13, group).transpose(1, 2))
        hidden = _checked_swiglu(gate_up, activation, fused_activation) if use_fused else activation(gate_up)
        del gate_up
        # Reuse the input buffer once the first GEMM finishes on this stream.
        torch.bmm(hidden, _weights(w2, group).transpose(1, 2), out=rows)
        del hidden


@torch.no_grad()
def batched_experts(
    gathered: torch.Tensor,
    sorted_ids: torch.Tensor,
    counts: list[int],
    w13: torch.Tensor,
    w2: torch.Tensor,
    activation: Callable[[torch.Tensor], torch.Tensor],
    fused_activation: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply one local head's interleaved gate/up and down projections in route order."""
    batches, positions, length = _packed_layout(sorted_ids, counts)
    packed = gathered.new_zeros(length, gathered.shape[-1])
    packed.index_copy_(0, positions, gathered)
    _run_batches(packed, batches, w13, w2, activation, fused_activation)
    return packed.index_select(0, positions)


@torch.no_grad()
def try_packed_experts(x, ids, weights, w13, w2, activation, fused_activation, combine_kernel):
    """Run one local head directly in packed order. Return None to use the original path."""
    if x.dtype != torch.bfloat16 or not x.numel() or x.shape[1] != 512 or ids.shape[1] != 8 or weights.dtype != torch.float32:
        return None
    verified = _FUSED_COMBINE_STATUS.get(x.device)
    if verified is False:
        return None

    sorted_ids, order = torch.sort(ids.flatten(), stable=True)
    edges = torch.arange(w13.shape[0] + 1, device=x.device, dtype=ids.dtype)
    counts = torch.searchsorted(sorted_ids, edges).diff().tolist()
    batches, positions, length = _packed_layout(sorted_ids, counts)
    # Scatter just the row indices. Padding reads token zero and is never reduced.
    tokens = order.new_zeros(length)
    tokens.scatter_(0, positions, order // ids.shape[1])
    # EP8 takes a strided column of the token-major input for each local head.
    packed = x.contiguous().index_select(0, tokens)
    _run_batches(packed, batches, w13, w2, activation, fused_activation)

    # Invert the packed layout and accumulate in expert ID order, not top-k score order.
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, positions)
    expert_order = ids.argsort(dim=1)
    rows = inverse.view_as(ids).gather(1, expert_order)
    scales = weights.gather(1, expert_order)
    out = x.new_empty(x.shape, dtype=torch.float32)
    try:
        combine_kernel[(len(x),)](packed, rows, scales, out, D=x.shape[1], TOP_K=ids.shape[1], enable_fp_fusion=False)
        if verified is None:
            # The reference rounds FP32 multiply and add separately, then casts once.
            stride = (len(x) + 127) // 128
            ref = torch.zeros_like(out[::stride])
            for i in range(ids.shape[1]):
                ref.add_(packed.index_select(0, rows[::stride, i]).float() * scales[::stride, i, None])
            if not torch.equal(out[::stride], ref):
                raise ValueError("packed reduction differs from ordered FP32 multiply and add")
            _FUSED_COMBINE_STATUS[x.device] = True
            logger.info("MAGI-2 using verified packed expert reduction on {}", x.device)
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:
        _FUSED_COMBINE_STATUS[x.device] = False
        logger.warning("MAGI-2 falling back to index_add on {}: {}", x.device, exc)
        return None
    return out.bfloat16()


@torch.no_grad()
def try_packed_heads(tokens, ids, weights, w13, w2, num_experts, activation, fused_activation, combine_kernel):
    """EP16 owns one head and EP8 owns two. Reuse the packed workspace one head at a time."""
    outputs = []
    for h in range(tokens.shape[1]):
        # Expert IDs restart at zero for each head. Weight rows are head-major.
        rows = slice(h * num_experts, (h + 1) * num_experts)
        result = try_packed_experts(tokens[:, h], ids[h], weights[h], w13[rows], w2[rows], activation, fused_activation, combine_kernel)
        if result is None:
            return None
        outputs.append(result)
    return outputs[0].unsqueeze(1) if len(outputs) == 1 else torch.stack(outputs, dim=1)
