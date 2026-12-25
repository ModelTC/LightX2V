# SPDX-License-Identifier: Apache-2.0
"""Quantized all-to-all of rank-major SP and EP tensors."""

import torch
import triton
import triton.language as tl

from lightx2v.common.ops.attn.ulysses_a2a import TorchUlyssesA2A
from lightx2v.common.ops.mm.nvfp4_grouped import pack_nvfp4


@triton.jit
def _codec(x, payload, scales, rows, stride_x, stride_t, gate, gate_peer, gate_token, H: tl.constexpr, D: tl.constexpr, FP4: tl.constexpr, ENCODE: tl.constexpr, B: tl.constexpr):
    peer = tl.program_id(1).to(tl.int64)
    row = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    mask = row < rows
    x_row = peer * stride_x + (row // H) * stride_t + (row % H) * D
    i = x_row[:, None] + tl.arange(0, D)[None, :]
    if FP4:
        j = (peer * rows * (D // 2 + D // 16) + row[:, None] * (D // 2)) + tl.arange(0, D // 2)[None, :]
        k = (peer * rows * (D // 2 + D // 16) + row[:, None] * (D // 16)) + tl.arange(0, D // 16)[None, :]
    else:
        j = peer * rows * (D + 4) + row[:, None] * D + tl.arange(0, D)[None, :]
        k = peer * rows * (D // 4 + 1) + row[:, None]
    if ENCODE:
        a = tl.load(x + i, mask[:, None], other=0.0).to(tl.float32)
        if FP4:
            q, s = pack_nvfp4(a, B, D, 1.0)
        else:
            s = tl.maximum(tl.max(tl.abs(a), 1), 1e-5)[:, None] / 448.0
            q = (a / s).to(tl.float8e4nv)
        tl.store(payload + j, q, mask[:, None])
        tl.store(scales + k, s, mask[:, None])
    else:
        q = tl.load(payload + j, mask[:, None], other=0.0)
        s = tl.load(scales + k, mask[:, None], other=0.0).to(tl.float32)
        if FP4:
            pair = tl.inline_asm_elementwise(
                "{ .reg .b8 b; cvt.u8.u32 b, $1; cvt.rn.f16x2.e2m1x2 $0, b; }",
                constraints="=r,r",
                args=[q.to(tl.uint32)],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            lo = pair.to(tl.uint16).to(tl.float16, bitcast=True)
            hi = (pair >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
            values = tl.join(lo, hi).reshape(B, D // 16, 16).to(tl.float32)
            a = (values * s[:, :, None]).reshape(B, D)
        else:
            a = q.to(tl.float32) * s
        if gate is not None:
            # Preserve the BF16 rounding of the former decode -> unpack -> gate path.
            g = tl.load(gate + peer * gate_peer + (row // H) * gate_token + row % H, mask, other=0.0)
            a = a.to(x.dtype.element_ty).to(tl.float32) * tl.sigmoid(g.to(tl.float32))[:, None]
        tl.store(x + i, a, mask[:, None])


def start_exchange(send, group, scheme, *, target=None, gate=None):
    """Exchange [peers, tokens, heads, dim] asynchronously, including a transposed EP input."""
    if gate is not None and (not scheme or gate.shape != send.shape[:3] or gate.stride(2) != 1):
        raise ValueError("A fused receive gate requires quantized communication and one contiguous gate per head")
    if not scheme:
        received, work = TorchUlyssesA2A.exchange(send.contiguous(), group, async_op=True)

        def wait():
            nonlocal received
            work.wait()
            out = received if target is None else target.copy_(received)
            del received
            return out

        return wait

    shape, dtype, device = send.shape, send.dtype, send.device
    peers, tokens, heads, d = shape
    fp4 = scheme == "fp4"
    rows = tokens * heads
    data_bytes = rows * (d // 2 if fp4 else d)
    scale_bytes = rows * (d // 16 if fp4 else 4)
    block = 2048 // d

    def codec(x, wire, encode):
        data, scales = wire.split((data_bytes, scale_bytes), dim=1)
        data = data.view(torch.uint8 if fp4 else torch.float8_e4m3fn)
        scales = scales.view(torch.float8_e4m3fn if fp4 else torch.float32)
        g = None if encode else gate
        gs = (0, 0) if g is None else g.stride()[:2]
        _codec[(triton.cdiv(rows, block), peers)](x, data, scales, rows, x.stride(0), x.stride(1), g, *gs, heads, d, fp4, encode, block)

    wire = send.new_empty((peers, data_bytes + scale_bytes), dtype=torch.uint8)
    codec(send, wire, True)
    received, work = TorchUlyssesA2A.exchange(wire, group, async_op=True)

    def finish():
        nonlocal received
        work.wait()
        out = target if target is not None else torch.empty(shape, dtype=dtype, device=device)
        codec(out, received, False)
        del received
        return out

    return finish


def quantized_all_to_all(send, group, scheme):
    return start_exchange(send, group, scheme)()
