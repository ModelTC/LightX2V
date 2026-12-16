"""Trainable Q/K RMSNorm and real-valued RoPE for LongCat-Image on MetaX."""

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16(value):
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _norm_rotate(Q, K, WQ, WK, Cos, Sin, YQ, YK, GQ, GK, DQ, DK, Partial, rows, start, num_tiles, EPS: tl.constexpr, H: tl.constexpr, D: tl.constexpr, R: tl.constexpr, BACKWARD: tl.constexpr):
    tile = tl.program_id(0)
    branch = tl.program_id(1)
    row = tile * R + tl.arange(0, R)
    pair = tl.arange(0, D // 2)
    valid = row[:, None] < rows
    local = row[:, None] * D + 2 * pair[None, :]
    joint = (row[:, None] + start) * D + 2 * pair[None, :]
    freq = ((row + start) // H)[:, None] * D + 2 * pair[None, :]

    x = tl.where(branch == 0, Q, K)
    weight = tl.where(branch == 0, WQ, WK)
    xe = tl.load(x + local, mask=valid, other=0).to(tl.float32)
    xo = tl.load(x + local + 1, mask=valid, other=0).to(tl.float32)
    we = tl.load(weight + 2 * pair).to(tl.float32)
    wo = tl.load(weight + 2 * pair + 1).to(tl.float32)
    ce = tl.load(Cos + freq, mask=valid, other=0)
    co = tl.load(Cos + freq + 1, mask=valid, other=0)
    se = tl.load(Sin + freq, mask=valid, other=0)
    so = tl.load(Sin + freq + 1, mask=valid, other=0)
    inv = tl.rsqrt(tl.sum(xe * xe + xo * xo, axis=1) / D + EPS)
    if BACKWARD:
        grad = tl.where(branch == 0, GQ, GK)
        ge = tl.load(grad + joint, mask=valid, other=0).to(tl.float32)
        go = tl.load(grad + joint + 1, mask=valid, other=0).to(tl.float32)
        # Real RoPE casts its two FP32 branches to BF16 before they accumulate.
        de = _bf16(_bf16(ge * ce) + _bf16(go * so))
        do = _bf16(_bf16(go * co) - _bf16(ge * se))
        ae = de * we[None, :]
        ao = do * wo[None, :]
        coeff = tl.sum(ae * xe + ao * xo, axis=1) / D * inv * inv
        dest = tl.where(branch == 0, DQ, DK)
        tl.store(dest + local, _bf16(inv[:, None] * (ae - xe * coeff[:, None])), mask=valid)
        tl.store(dest + local + 1, _bf16(inv[:, None] * (ao - xo * coeff[:, None])), mask=valid)
        dw = Partial + (branch * num_tiles + tile) * D + 2 * pair
        tl.store(dw, tl.sum(de * (xe * inv[:, None]), axis=0))
        tl.store(dw + 1, tl.sum(do * (xo * inv[:, None]), axis=0))
    else:
        # Native RMSNorm casts only once, after multiplying its affine weight.
        even = _bf16((xe * inv[:, None]) * we[None, :])
        odd = _bf16((xo * inv[:, None]) * wo[None, :])
        dest = tl.where(branch == 0, YQ, YK)
        tl.store(dest + joint, _bf16(even * ce - odd * se), mask=valid)
        tl.store(dest + joint + 1, _bf16(odd * co + even * so), mask=valid)


def _streams(iq, ik, wiq, wik, tq, tk, wtq, wtk):
    image_start = 0 if tq is None else tq.shape[1] * iq.shape[2]
    yield iq, ik, wiq, wik, image_start
    if tq is not None:
        yield tq, tk, wtq, wtk, 0


class _TrainableNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, iq, ik, wiq, wik, tq, tk, wtq, wtk, cos, sin, eps):
        text_len = 0 if tq is None else tq.shape[1]
        heads, width = iq.shape[-2:]
        joint_q, joint_k = iq.new_empty((2, 1, text_len + iq.shape[1], heads, width)).unbind()
        for q, k, wq, wk, start in _streams(iq, ik, wiq, wik, tq, tk, wtq, wtk):
            rows = q.shape[1] * heads
            tiles = triton.cdiv(rows, 16)
            _norm_rotate[(tiles, 2)](
                q,
                k,
                wq,
                wk,
                cos,
                sin,
                joint_q,
                joint_k,
                q,
                k,
                q,
                k,
                q,
                rows,
                start,
                tiles,
                eps,
                heads,
                width,
                16,
                False,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(iq, ik, wiq, wik, tq, tk, wtq, wtk, cos, sin)
        ctx.eps = eps
        return joint_q, joint_k

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        iq, ik, wiq, wik, tq, tk, wtq, wtk, cos, sin = ctx.saved_tensors
        heads, width = iq.shape[-2:]
        grad_q, grad_k = grad_q.contiguous(), grad_k.contiguous()
        results = []
        for q, k, wq, wk, start in _streams(iq, ik, wiq, wik, tq, tk, wtq, wtk):
            rows = q.shape[1] * heads
            tiles = triton.cdiv(rows, 16)
            dq, dk = torch.empty_like(q), torch.empty_like(k)
            partial = torch.empty((2, tiles, width), device=q.device, dtype=torch.float32)
            _norm_rotate[(tiles, 2)](
                q,
                k,
                wq,
                wk,
                cos,
                sin,
                q,
                k,
                grad_q,
                grad_k,
                dq,
                dk,
                partial,
                rows,
                start,
                tiles,
                ctx.eps,
                heads,
                width,
                16,
                True,
                enable_fp_fusion=False,
            )
            dwq, dwk = partial.sum(dim=1).to(wq.dtype).unbind()
            results.extend((dq, dk, dwq, dwk))
        if tq is None:
            results.extend((None,) * 4)
        return *results, None, None, None


def trainable_norm_rope(attn, image_q, image_k, text_q, text_k, frequencies):
    """Return joined Q/K, or None when the standard normalization path is needed."""
    if image_q.shape != image_k.shape or (text_q is None) != (text_k is None):
        return None
    if text_q is not None and text_q.shape != text_k.shape:
        return None
    if frequencies is None or len(frequencies) != 2:
        return None
    streams = [image_q, image_k]
    norms = [attn.norm_q, attn.norm_k]
    if text_q is not None:
        streams.extend((text_q, text_k))
        norms.extend((attn.norm_added_q, attn.norm_added_k))
    if not all(x.is_cuda and x.device == image_q.device and x.dtype == torch.bfloat16 and x.ndim == 4 and x.shape[0] == 1 and x.shape[1] > 0 and x.shape[2:] == (attn.heads, 128) for x in streams):
        return None
    if not all(
        type(norm) is torch.nn.RMSNorm
        and norm.weight is not None
        and norm.normalized_shape == (128,)
        and norm.weight.shape == (128,)
        and norm.weight.device == image_q.device
        and norm.weight.dtype == torch.bfloat16
        and norm.eps is not None
        and norm.eps == norms[0].eps
        and not (norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks)
        for norm in norms
    ):
        return None
    tokens = image_q.shape[1] + (text_q.shape[1] if text_q is not None else 0)
    if not all(f.shape == (tokens, 128) and f.dtype == torch.float32 and f.device == image_q.device and not f.requires_grad for f in frequencies):
        return None
    text = (None,) * 4 if text_q is None else (text_q.contiguous(), text_k.contiguous(), norms[2].weight.contiguous(), norms[3].weight.contiguous())
    return _TrainableNormRoPE.apply(
        image_q.contiguous(),
        image_k.contiguous(),
        norms[0].weight.contiguous(),
        norms[1].weight.contiguous(),
        *text,
        *(f.contiguous() for f in frequencies),
        norms[0].eps,
    )
