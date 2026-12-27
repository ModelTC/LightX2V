"""PyTorch attention for MAGI-2."""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _attend(q, k, v, out, scale, bias=None):
    # Bound the score tensor even when SDPA selects its math backend.
    rows = max(1, (16 * 1024 * 1024) // (q.shape[1] * k.shape[0]))
    gqa = q.shape[1] != k.shape[1]
    k = k.transpose(0, 1).unsqueeze(0)
    v = v.transpose(0, 1).unsqueeze(0)
    for start in range(0, q.shape[0], rows):
        query = q[start : start + rows].transpose(0, 1).unsqueeze(0)
        result = F.scaled_dot_product_attention(query, k, v, attn_mask=bias, scale=scale, enable_gqa=gqa)
        out[start : start + rows] = result[0].transpose(0, 1)


def attention_with_lse(q, k, v):
    """GQA with a bounded score matrix and the same output types as FlashAttention 2."""
    seq, heads, dim = q.shape
    groups = k.size(1)
    rows = max(1, (16 * 1024 * 1024) // (heads * seq))
    out = torch.empty_like(q)
    lse = q.new_empty((seq, heads), dtype=torch.float32)
    keys = k.permute(1, 2, 0).float()
    values = v.transpose(0, 1).float()
    for start in range(0, seq, rows):
        query = q[start : start + rows].transpose(0, 1)
        scores = (query.reshape(groups, -1, dim).float() @ keys) * dim**-0.5
        lse[start : start + rows] = scores.logsumexp(-1).view(heads, -1).T
        result = scores.softmax(-1) @ values
        out[start : start + rows] = result.view(heads, -1, dim).transpose(0, 1)
    return out, lse


def sink_attention(q, k, v, sinks_local, used_tokens, softmax_scale):
    """Attend over valid rows and a per-head virtual key with zero value."""
    used = used_tokens if 0 < used_tokens <= q.shape[0] else q.shape[0]
    out = torch.zeros_like(q, memory_format=torch.contiguous_format)
    if not used:
        return out

    k, v = k[:used], v[:used]
    if sinks_local is None:
        _attend(q[:used], k, v, out[:used], softmax_scale)
    else:
        k = F.pad(k, (0, 0, 0, 0, 0, 1))
        v = F.pad(v, (0, 0, 0, 0, 0, 1))
        bias = q.new_zeros((1, q.shape[1], 1, used + 1), dtype=torch.float32)
        bias[0, :, 0, -1] = sinks_local
        # Fused SDPA can misread the broadcast per-head bias with a padded key.
        with sdpa_kernel(SDPBackend.MATH):
            _attend(q[:used], k, v, out[:used], softmax_scale, bias)
    return out


def _windows(q_ranges, k_ranges):
    # Sweep query endpoints because video blocks and global tail ranges overlap.
    events = {}
    for index, ((q0, q1), span) in enumerate(zip(q_ranges.tolist(), k_ranges.tolist())):
        if q0 < q1 and span[0] < span[1]:
            events.setdefault(q0, []).append((index, span))
            events.setdefault(q1, []).append((index, None))

    active = {}
    edges = sorted(events)
    for start, end in zip(edges, edges[1:]):
        for index, span in events[start]:
            if span is None:
                del active[index]
            else:
                active[index] = span
        if not active:
            continue
        # Each visible key participates exactly once in the same softmax.
        spans = []
        for lo, hi in sorted(active.values()):
            if spans and lo <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], hi)
            else:
                spans.append([lo, hi])
        yield start, end, spans


def block_attention(q, k, v, q_ranges, k_ranges, softmax_scale):
    """Run Refiner GQA on each query interval's union of visible key ranges."""
    out = torch.zeros_like(q, memory_format=torch.contiguous_format)
    for start, end, spans in _windows(q_ranges, k_ranges):
        if len(spans) == 1:
            lo, hi = spans[0]
            keys, values = k[lo:hi], v[lo:hi]
        else:
            keys = torch.cat([k[lo:hi] for lo, hi in spans])
            values = torch.cat([v[lo:hi] for lo, hi in spans])
        _attend(q[start:end], keys, values, out[start:end], softmax_scale)
    return out
