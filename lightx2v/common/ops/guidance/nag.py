import torch
import torch.distributed as dist


def apply_normalized_attention_guidance(x_positive, x_negative, nag_scale, nag_tau, nag_alpha, tp_group=None, inplace=False):
    """Apply NAG to matching channel-last attention outputs such as [T, C].

    Inputs are finite and have the same floating-point dtype, shape, and device.
    The norm is computed over channels for each query. Pass a process group only
    when its ranks hold channel shards of the same queries.

    With inplace=True, x_negative must be writable, disposable, and disjoint
    from x_positive. The result is written to x_negative. Reduced-precision
    inputs use a float32 work buffer in either mode. The identity cases
    (scale=1 or alpha=0) return x_positive directly.
    """
    if nag_scale == 1 or nag_alpha == 0:
        return x_positive

    accumulation_dtype = torch.float64 if x_positive.dtype == torch.float64 else torch.float32
    guided = x_negative.to(dtype=accumulation_dtype, copy=not inplace)
    # P + (scale - 1) * (P - N) preserves P when both branches agree.
    guided.sub_(x_positive).mul_(1.0 - nag_scale).add_(x_positive)

    positive_norm = torch.linalg.vector_norm(x_positive, ord=1, dim=-1, keepdim=True, dtype=accumulation_dtype)
    guided_norm = torch.linalg.vector_norm(guided, ord=1, dim=-1, keepdim=True)
    if tp_group is not None:
        norms = torch.stack((positive_norm, guided_norm))
        dist.all_reduce(norms, op=dist.ReduceOp.SUM, group=tp_group)
        positive_norm, guided_norm = norms.unbind(0)

    # A zero guided row stays zero under clipping. Only replace zero divisors.
    denominator = guided_norm.masked_fill(guided_norm == 0, 1)
    clip = (positive_norm * nag_tau / denominator).clamp_max_(1)
    guided.mul_(clip.mul_(nag_alpha)).add_(x_positive, alpha=1.0 - nag_alpha)

    if inplace and guided is not x_negative:
        return x_negative.copy_(guided)
    return guided.to(dtype=x_positive.dtype)
