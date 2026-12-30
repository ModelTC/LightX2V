# SPDX-License-Identifier: Apache-2.0
"""Single-device MiniMax-H3 DiT, keeping intermediate activations in WMMA panels."""

import torch
import triton
import triton.language as tl
from loguru import logger

from lightx2v_platform.ops import rocm_h3_gemm as gemm
from lightx2v_platform.ops.rocm_h3_attention import attention


@triton.jit
def _adaln_panel(x, weight, scale, shift, indices, out, WIDTH: tl.constexpr, STRIDE: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    table = tl.load(indices + row) * STRIDE + cols
    data = tl.load(x + row * WIDTH + cols, mask, 0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(data * data, axis=0) / WIDTH + EPS)
    norm_weight = tl.load(weight + cols, mask, 0).to(tl.float32)
    scale_value = tl.load(scale + table, mask, 0).to(tl.float32)
    shift_value = tl.load(shift + table, mask, 0).to(tl.float32)
    modulated = (data * inv_rms * norm_weight) * (1.0 + scale_value) + shift_value
    off = ((row // 128) * (WIDTH // 16) + cols // 16) * 2048 + row % 128 * 16 + cols % 16
    tl.store(out + off, modulated, mask)


def _panel(norm, x, shift, scale, indices):
    m, n = x.shape
    weight = norm._get_actual_weight()
    if weight.numel() != n or not weight.is_contiguous() or weight.device != x.device:
        raise ValueError("Unexpected H3 RMSNorm weight")
    out = x.new_empty((((m + 127) // 128) * 128, n))
    if m % 128:
        out.view(-1, n // 16, 128, 16)[-1, :, m % 128 :, :].zero_()
    _adaln_panel[(m,)](x, weight, scale, shift, indices, out, n, scale.stride(0), norm.eps, 8192, num_warps=8)
    return out


def _ffn(packed, x, up, down, gate, indices):
    # Limit live SwiGLU activations to 32K rows. Every split starts on a panel boundary.
    up, down = gemm.tile(up, pair=True), gemm.tile(down)
    out = torch.empty_like(x)
    for start in range(0, len(x), 32768):
        end = min(start + 32768, len(x))
        size = end - start
        activated = gemm.run(packed[start : start + 32768], up, size, 1, group=10)
        gemm.run(activated, down, size, 2, out=out[start:end], residual=(x[start:end], gate, indices[start:end]))
        del activated
    return out


def infer_block(infer, weights, x, info, modulation):
    indices = info.adaln_indices
    if (
        torch.is_grad_enabled()
        or info.sequence_parallel_state is not None
        or infer.tp_size != 1
        or infer.use_lora_consumer
        or infer.use_fused_qkv
        or infer.infer_dtype != torch.bfloat16
        or x.shape != (len(x), 5376)
        or not 8192 <= len(x) <= 120000
        or not x.is_cuda
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or indices.numel() != len(x)
        or indices.dtype not in (torch.int64, torch.int32)
        or indices.device != x.device
        or modulation.dtype != x.dtype
        or modulation.device != x.device
        or modulation.ndim != 2
        or modulation.shape[1] != 6 * 5376
        or not 0 < modulation.shape[0] < 65536
        or not modulation.is_contiguous()
    ):
        raise ValueError("H3 ROCm WMMA requires a single-device native BF16 inference block with 8192 to 120000 packed tokens")
    attn = weights.attn
    layers = [attn.to_q, attn.to_k, attn.to_v, attn.to_out, weights.ff.in_proj, weights.ff.out_proj]
    if any(p.has_lora_branch or getattr(p, "bias", None) is not None or hasattr(p, "bias_diff") for p in layers):
        raise ValueError("H3 ROCm WMMA requires bias-free projections with merged adapters")
    mats = [p._get_actual_weight().T for p in layers]
    if any(p.dtype != x.dtype or p.device != x.device for p in mats) or [p.shape for p in mats] != [(7168, 5376)] * 3 + [(5376, 7168), (28672, 5376), (5376, 14336)]:
        raise ValueError("Unsupported H3 ROCm projection weights")
    m = len(x)
    sparse = infer.config.get("h3_rocm_sparse", False)
    if infer.block_idx == 0:
        logger.info("MiniMax-H3 gfx1151 WMMA, {} tokens, sparse={}", m, sparse)
    torch._assert_async(((indices >= 0) & (indices < modulation.shape[0])).all(), "Invalid H3 modulation index")
    idx = indices.reshape(-1).to(torch.int32).contiguous()
    s1, c1, g1, s2, c2, g2 = modulation.chunk(6, dim=-1)
    z = _panel(weights.norm1, x, s1, c1, idx)
    q, k, v = infer._apply_qk_norm_rope(attn, info.rotary_emb, *[gemm.run(z, gemm.tile(p), m, 2, group=10) for p in mats[:3]])
    del z
    data = attention(q.contiguous(), k.contiguous(), v.contiguous(), infer.scheduler, infer.block_idx, sparse=sparse, ref2av=infer.config.get("model_variant") == "ref2av")
    del q, k, v
    if data is None:
        raise RuntimeError("H3 ROCm attention unavailable. Check HIPRTC support and input shape, or disable h3_rocm_wmma and h3_rocm_sparse.")
    hidden = gemm.run(data, gemm.tile(mats[3]), m, 2, group=10, residual=(x, g1, idx))
    del data
    normed = _panel(weights.norm2, hidden, s2, c2, idx)
    return _ffn(normed, hidden, mats[4], mats[5], g2, idx)
