"""Interleaved complex RoPE for training with Cambricon's real-valued rotary op."""

import torch


class _ComplexRotary(torch.autograd.Function):
    @staticmethod
    def _rotate(x, sin, cos):
        from torch_mlu_ops import apply_rotary

        # The caller supplies BF16 activations. This private FP32 buffer can
        # serve as both input and output and preserves the precision of the table.
        work = x.to(dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)
        apply_rotary(work, sin, cos, position_ids=None, cu_seqlens=None, interleaved=True, discrete=False, dynamic_ntk=False, max_seqlen=x.size(1), output=work)
        return work.to(x.dtype)

    @staticmethod
    def forward(ctx, query, key, sin, cos):
        ctx.save_for_backward(sin, cos)
        return _ComplexRotary._rotate(query, sin, cos), _ComplexRotary._rotate(key, sin, cos)

    @staticmethod
    def backward(ctx, grad_query, grad_key):
        sin, cos = ctx.saved_tensors
        # For fixed frequencies the Jacobian transpose is the conjugate rotation.
        dq, dk = _ComplexRotary.apply(grad_query, grad_key, -sin, cos)
        return dq, dk, None, None


def supports_mlu_complex_rope(query, key, frequencies):
    return (
        query.ndim == 4
        and 1 <= query.size(0) <= 10240
        and query.numel() > 0
        and query.shape == key.shape
        and query.device.type == "mlu"
        and query.device == key.device == frequencies.device
        and query.dtype == key.dtype == torch.bfloat16
        and frequencies.dtype == torch.complex64
        and not frequencies.requires_grad
        and 2 <= query.size(-1) <= 256
        and query.size(-1) % 2 == 0
        and frequencies.shape == (query.size(1), query.size(-1) // 2)
    )


def mlu_interleaved_rope(query, key, sin, cos):
    """Rotate a pair of activation tensors using precomputed real tables."""
    return _ComplexRotary.apply(query, key, sin, cos)


def mlu_complex_rope(query, key, frequencies):
    parts = torch.view_as_real(frequencies.resolve_conj())
    cos = parts[..., 0].repeat_interleave(2, dim=-1)
    sin = parts[..., 1].repeat_interleave(2, dim=-1)
    return mlu_interleaved_rope(query, key, sin, cos)
