# SPDX-License-Identifier: Apache-2.0
"""Persistent Ascend NPU Triton kernels for Qwen-Image DiT hot paths.

Scoped strictly to the dual-chip winning paths on Ascend 950 / Ascend 910B:
1. ``qwen_image_qk_rmsnorm_rope``: fused Q/K RMSNorm + interleaved FP32 RoPE
   for ``QwenImageTransformerInfer.infer_img_qkv`` and ``infer_txt_qkv``.
2. ``qwen_image_layernorm_modulate_select01``: fused affine-free LayerNorm +
   ``zero_cond_t`` 0/1 modulation selection (``shift``/``scale``/``gate``) for
   ``QwenImageTransformerInfer.infer_img_qkv`` and ``infer_ffn`` when
   ``modulate_index is not None`` (e.g. ``qwen_image_i2i_2511``).
"""

from __future__ import annotations

import math

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

try:
    import torch_npu
except ImportError:
    torch_npu = None


_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_SUPPORTED_LN_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_INDEX_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool)
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_GRID = 65535
_HEAD_DIM = 128
_MIN_LN_MOD_SELECT01_ROWS = 1024

_HAS_NPU_TRITON: bool | None = None
_NUM_VECTORCORE_CACHE: dict[int, int] = {}
_WARMED_SPECS: set[tuple] = set()


def _has_npu_triton_backend() -> bool:
    global _HAS_NPU_TRITON
    if _HAS_NPU_TRITON is not None:
        return _HAS_NPU_TRITON
    if triton is None or torch_npu is None or not hasattr(torch, "npu") or not torch.npu.is_available():
        _HAS_NPU_TRITON = False
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
        _HAS_NPU_TRITON = target.backend in ("npu", "ascend")
    except Exception:
        _HAS_NPU_TRITON = False
    return _HAS_NPU_TRITON


def _npu_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def _get_num_vectorcore(device: torch.device) -> int:
    dev_idx = _npu_device_index(device)
    cached = _NUM_VECTORCORE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    n_vc = 0
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        val = int(props.get("num_vectorcore", 0))
        if val > 0:
            n_vc = val
    except Exception:
        n_vc = 0
    if n_vc > 0:
        _NUM_VECTORCORE_CACHE[dev_idx] = n_vc
        return n_vc
    return 40


def _is_stream_capturing(device: torch.device) -> bool:
    if not hasattr(torch, "npu"):
        return False
    fn = getattr(torch.npu, "is_current_stream_capturing", None)
    if fn is None:
        return False
    with torch.npu.device(_npu_device_index(device)):
        return bool(fn())


def _is_valid_eps(eps: object) -> bool:
    return isinstance(eps, (int, float)) and not isinstance(eps, bool) and math.isfinite(eps) and eps > 0


def _is_plain_npu_tensor(
    t: object,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = _SUPPORTED_DTYPES,
    require_contiguous: bool = True,
) -> bool:
    if type(t) not in (torch.Tensor, torch.nn.Parameter):
        return False
    if t.layout != torch.strided or t.is_nested:
        return False
    if t.device.type != "npu" or t.dtype not in allowed_dtypes:
        return False
    if t.numel() == 0 or t.is_neg() or t.is_conj():
        return False
    if torch.is_grad_enabled() and t.requires_grad:
        return False
    if require_contiguous:
        if not t.is_contiguous():
            return False
    elif t.ndim == 0 or t.stride(-1) != 1:
        return False
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(t)) in _PLAIN_NPU_FORMATS


def _choose_bh(heads: int) -> int:
    if heads <= 4:
        return max(1, triton.next_power_of_2(heads))
    return 8


def _choose_ln_block_n(dim: int) -> int:
    if dim <= 1024:
        return max(16, triton.next_power_of_2(dim))
    return 1024


if triton is not None:

    @triton.jit(do_not_specialize=["S", "H", "cos_row_stride", "sin_row_stride"])
    def _qwen_image_qk_rmsnorm_rope_npu_kernel(
        q_ptr,
        k_ptr,
        wq_ptr,
        wk_ptr,
        cos_ptr,
        sin_ptr,
        oq_ptr,
        ok_ptr,
        S,
        H,
        cos_row_stride,
        sin_row_stride,
        eps,
        BH: tl.constexpr,
    ):
        pid = tl.program_id(0)
        stride_p = tl.num_programs(0)
        zero64 = tl.full((), 0, tl.int64)
        s64 = zero64 + S
        h64 = zero64 + H
        cos_rs64 = zero64 + cos_row_stride
        sin_rs64 = zero64 + sin_row_stride
        tok_stride64 = h64 * 128

        d_offs64 = zero64 + tl.arange(0, 128)
        half_offs64 = zero64 + tl.arange(0, 64)
        h_offs64 = zero64 + tl.arange(0, BH)

        # Load 1D even/odd RMSNorm weights without tl.split after control flow.
        wq0 = tl.load(wq_ptr + half_offs64 * 2).to(tl.float32)
        wq1 = tl.load(wq_ptr + half_offs64 * 2 + 1).to(tl.float32)
        wk0 = tl.load(wk_ptr + half_offs64 * 2).to(tl.float32)
        wk1 = tl.load(wk_ptr + half_offs64 * 2 + 1).to(tl.float32)

        tok = zero64 + pid
        while tok < s64:
            c = tl.load(cos_ptr + tok * cos_rs64 + half_offs64).to(tl.float32)
            s = tl.load(sin_ptr + tok * sin_rs64 + half_offs64).to(tl.float32)
            tok_base = tok * tok_stride64

            # Phase 1: Q heads (zero-branch persistent loop)
            hb = zero64
            while hb < h64:
                cur_h = hb + h_offs64
                h_mask = (cur_h < h64)[:, None]
                base_off = tok_base + cur_h[:, None] * 128 + d_offs64[None, :]
                q_raw = tl.load(q_ptr + base_off, mask=h_mask, other=0.0)
                q0, q1 = tl.split(tl.reshape(q_raw.to(tl.float32), (BH, 64, 2)))
                ms = (tl.sum(q0 * q0, axis=1, keep_dims=True) + tl.sum(q1 * q1, axis=1, keep_dims=True)) * (1.0 / 128.0)
                rstd = tl.rsqrt(ms + eps)
                n0 = (q0 * rstd * wq0[None, :]).to(q_raw.dtype).to(tl.float32)
                n1 = (q1 * rstd * wq1[None, :]).to(q_raw.dtype).to(tl.float32)
                o0 = (n0 * c[None, :] - n1 * s[None, :]).to(q_raw.dtype)
                o1 = (n0 * s[None, :] + n1 * c[None, :]).to(q_raw.dtype)
                tl.store(oq_ptr + base_off, tl.interleave(o0, o1), mask=h_mask)
                hb += BH

            # Phase 2: K heads (zero-branch persistent loop)
            hb = zero64
            while hb < h64:
                cur_h = hb + h_offs64
                h_mask = (cur_h < h64)[:, None]
                base_off = tok_base + cur_h[:, None] * 128 + d_offs64[None, :]
                k_raw = tl.load(k_ptr + base_off, mask=h_mask, other=0.0)
                k0, k1 = tl.split(tl.reshape(k_raw.to(tl.float32), (BH, 64, 2)))
                ms = (tl.sum(k0 * k0, axis=1, keep_dims=True) + tl.sum(k1 * k1, axis=1, keep_dims=True)) * (1.0 / 128.0)
                rstd = tl.rsqrt(ms + eps)
                n0 = (k0 * rstd * wk0[None, :]).to(k_raw.dtype).to(tl.float32)
                n1 = (k1 * rstd * wk1[None, :]).to(k_raw.dtype).to(tl.float32)
                o0 = (n0 * c[None, :] - n1 * s[None, :]).to(k_raw.dtype)
                o1 = (n0 * s[None, :] + n1 * c[None, :]).to(k_raw.dtype)
                tl.store(ok_ptr + base_off, tl.interleave(o0, o1), mask=h_mask)
                hb += BH

            tok += stride_p

    @triton.jit(do_not_specialize=["rows"])
    def _qwen_image_ln_mod_select01_npu_kernel(
        x_ptr,
        sh0_ptr,
        sc0_ptr,
        gt0_ptr,
        sh1_ptr,
        sc1_ptr,
        gt1_ptr,
        idx_ptr,
        out_ptr,
        gate_out_ptr,
        rows,
        eps,
        DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_TILES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        stride_p = tl.num_programs(0)
        zero64 = tl.full((), 0, tl.int64)
        rows64 = zero64 + rows
        dim64 = zero64 + DIM
        offs_n = tl.arange(0, BLOCK_N)
        offs_n64 = zero64 + offs_n
        inv_dim = 1.0 / DIM

        row = zero64 + pid
        while row < rows64:
            row_base = row * dim64
            # Pass 1: Chan's parallel Welford over hidden-dim tiles (mask-free on full tiles).
            mean = 0.0
            m2 = 0.0
            count = 0.0
            for ti in tl.static_range(0, NUM_TILES):
                col64 = ti * BLOCK_N + offs_n64
                if (ti + 1) * BLOCK_N <= DIM:
                    tile_nf = BLOCK_N * 1.0
                    xv = tl.load(x_ptr + row_base + col64).to(tl.float32)
                    t_mean = tl.sum(xv, axis=0) / tile_nf
                    t_diff = xv - t_mean
                else:
                    col = ti * BLOCK_N + offs_n
                    mask = col < DIM
                    tile_nf = (DIM - ti * BLOCK_N) * 1.0
                    xv = tl.load(x_ptr + row_base + col64, mask=mask, other=0.0).to(tl.float32)
                    t_mean = tl.sum(xv, axis=0) / tile_nf
                    t_diff = tl.where(mask, xv - t_mean, 0.0)
                t_m2 = tl.sum(t_diff * t_diff, axis=0)
                new_count = count + tile_nf
                delta = t_mean - mean
                mean = mean + delta * (tile_nf / new_count)
                m2 = m2 + t_m2 + delta * delta * (count * tile_nf / new_count)
                count = new_count

            rstd = tl.rsqrt(m2 * inv_dim + eps)
            use1 = tl.load(idx_ptr + row) != 0

            # Pass 2: normalize, select 0/1 modulation parameters, write modulated output + gate.
            for ti in tl.static_range(0, NUM_TILES):
                col64 = ti * BLOCK_N + offs_n64
                if (ti + 1) * BLOCK_N <= DIM:
                    x_raw = tl.load(x_ptr + row_base + col64)
                    sh0 = tl.load(sh0_ptr + col64)
                    sh1 = tl.load(sh1_ptr + col64)
                    sc0 = tl.load(sc0_ptr + col64)
                    sc1 = tl.load(sc1_ptr + col64)
                    gt0 = tl.load(gt0_ptr + col64)
                    gt1 = tl.load(gt1_ptr + col64)
                    sh = tl.where(use1, sh1, sh0).to(tl.float32)
                    sc = tl.where(use1, sc1, sc0).to(tl.float32)
                    gt = tl.where(use1, gt1, gt0)
                    normed = ((x_raw.to(tl.float32) - mean) * rstd).to(x_raw.dtype)
                    out = (normed.to(tl.float32) * (1.0 + sc) + sh).to(x_raw.dtype)
                    tl.store(out_ptr + row_base + col64, out)
                    tl.store(gate_out_ptr + row_base + col64, gt)
                else:
                    col = ti * BLOCK_N + offs_n
                    mask = col < DIM
                    x_raw = tl.load(x_ptr + row_base + col64, mask=mask, other=0.0)
                    sh0 = tl.load(sh0_ptr + col64, mask=mask, other=0.0)
                    sh1 = tl.load(sh1_ptr + col64, mask=mask, other=0.0)
                    sc0 = tl.load(sc0_ptr + col64, mask=mask, other=0.0)
                    sc1 = tl.load(sc1_ptr + col64, mask=mask, other=0.0)
                    gt0 = tl.load(gt0_ptr + col64, mask=mask, other=0.0)
                    gt1 = tl.load(gt1_ptr + col64, mask=mask, other=0.0)
                    sh = tl.where(use1, sh1, sh0).to(tl.float32)
                    sc = tl.where(use1, sc1, sc0).to(tl.float32)
                    gt = tl.where(use1, gt1, gt0)
                    normed = ((x_raw.to(tl.float32) - mean) * rstd).to(x_raw.dtype)
                    out = (normed.to(tl.float32) * (1.0 + sc) + sh).to(x_raw.dtype)
                    tl.store(out_ptr + row_base + col64, out, mask=mask)
                    tl.store(gate_out_ptr + row_base + col64, gt, mask=mask)

            row += stride_p


def _qk_spec_key(q: torch.Tensor, k: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, bh: int) -> tuple:
    return (
        "qwen_qk_rope",
        _npu_device_index(q.device),
        q.dtype,
        bh,
        tuple(t.data_ptr() % 16 == 0 for t in (q, k, wq, wk, cos, sin)),
    )


def _ln_s01_spec_key(
    x: torch.Tensor,
    sh0: torch.Tensor,
    sc0: torch.Tensor,
    gt0: torch.Tensor,
    sh1: torch.Tensor,
    sc1: torch.Tensor,
    gt1: torch.Tensor,
    idx: torch.Tensor,
    dim: int,
    block_n: int,
) -> tuple:
    return (
        "qwen_ln_s01",
        _npu_device_index(x.device),
        x.dtype,
        idx.dtype,
        dim,
        block_n,
        tuple(t.data_ptr() % 16 == 0 for t in (x, sh0, sc0, gt0, sh1, sc1, gt1, idx)),
    )


def _extract_cos_sin(freqs: object, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    if isinstance(freqs, tuple) and len(freqs) == 2:
        cos, sin = freqs
    elif isinstance(freqs, torch.Tensor) and not torch.is_complex(freqs) and freqs.ndim == 2 and freqs.shape == (seq_len, _HEAD_DIM):
        cos = freqs[:, :64]
        sin = freqs[:, 64:]
    else:
        return None
    if not (isinstance(cos, torch.Tensor) and isinstance(sin, torch.Tensor)):
        return None
    if cos.ndim == 3 and cos.shape == (seq_len, 1, 64):
        cos = cos.squeeze(1)
    if sin.ndim == 3 and sin.shape == (seq_len, 1, 64):
        sin = sin.squeeze(1)
    if cos.shape != (seq_len, 64) or sin.shape != (seq_len, 64):
        return None
    if cos.device != device or sin.device != device:
        return None
    if not (_is_plain_npu_tensor(cos, allowed_dtypes=(torch.float32,), require_contiguous=False) and _is_plain_npu_tensor(sin, allowed_dtypes=(torch.float32,), require_contiguous=False)):
        return None
    return cos, sin, cos.stride(0), sin.stride(0)


def _validate_qk_rmsnorm_rope(
    q: object,
    k: object,
    w_q: object,
    w_k: object,
    freqs: object,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int] | None:
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None or not _has_npu_triton_backend():
        return None
    if not _is_valid_eps(eps):
        return None
    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and isinstance(w_q, torch.Tensor) and isinstance(w_k, torch.Tensor)):
        return None
    if q.ndim != 3 or q.shape[-1] != _HEAD_DIM or any(n <= 0 for n in q.shape):
        return None
    if k.shape != q.shape or k.dtype != q.dtype or k.device != q.device:
        return None
    if w_q.shape != (_HEAD_DIM,) or w_k.shape != (_HEAD_DIM,):
        return None
    if w_q.dtype != q.dtype or w_k.dtype != q.dtype or w_q.device != q.device or w_k.device != q.device:
        return None
    if not (_is_plain_npu_tensor(q) and _is_plain_npu_tensor(k) and _is_plain_npu_tensor(w_q) and _is_plain_npu_tensor(w_k)):
        return None
    extracted = _extract_cos_sin(freqs, q.shape[0], q.device)
    if extracted is None:
        return None
    cos, sin, cos_rs, sin_rs = extracted
    bh = _choose_bh(q.shape[1])
    if _is_stream_capturing(q.device) and _qk_spec_key(q, k, w_q, w_k, cos, sin, bh) not in _WARMED_SPECS:
        return None
    return cos, sin, cos_rs, sin_rs, bh


def can_use_qwen_image_qk_rmsnorm_rope(
    q: object,
    k: object,
    w_q: object,
    w_k: object,
    freqs: object,
    eps: float = 1e-6,
) -> bool:
    return _validate_qk_rmsnorm_rope(q, k, w_q, w_k, freqs, eps=eps) is not None


def _launch_qwen_image_qk_rmsnorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cos_rs: int,
    sin_rs: int,
    bh: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    s, h, _ = q.shape
    num_vc = _get_num_vectorcore(q.device)
    grid = min(s, max(1, num_vc * 4), _MAX_GRID)
    out_q = torch.empty_like(q)
    out_k = torch.empty_like(k)
    dev_idx = _npu_device_index(q.device)
    capturing = _is_stream_capturing(q.device)
    with torch.npu.device(dev_idx):
        _qwen_image_qk_rmsnorm_rope_npu_kernel[(grid,)](
            q,
            k,
            w_q,
            w_k,
            cos,
            sin,
            out_q,
            out_k,
            s,
            h,
            cos_rs,
            sin_rs,
            float(eps),
            BH=bh,
        )
    if not capturing:
        _WARMED_SPECS.add(_qk_spec_key(q, k, w_q, w_k, cos, sin, bh))
    return out_q, out_k


def qwen_image_qk_rmsnorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    freqs: object,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    validated = _validate_qk_rmsnorm_rope(q, k, w_q, w_k, freqs, eps=eps)
    if validated is None:
        raise ValueError("Unsupported inputs for Ascend NPU Qwen-Image QK RMSNorm+RoPE kernel.")
    cos, sin, cos_rs, sin_rs, bh = validated
    return _launch_qwen_image_qk_rmsnorm_rope(q, k, w_q, w_k, cos, sin, cos_rs, sin_rs, bh, eps)


def _as_1d_mod_vec(t: object, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    if not isinstance(t, torch.Tensor):
        return None
    if t.shape not in ((dim,), (1, dim), (1, 1, dim)):
        return None
    if t.device != device or t.dtype != dtype:
        return None
    if not _is_plain_npu_tensor(t, allowed_dtypes=_SUPPORTED_LN_DTYPES, require_contiguous=True):
        return None
    return t if t.ndim == 1 else t.view(dim)


def _as_1d_index(index: object, rows: int, device: torch.device) -> torch.Tensor | None:
    if not isinstance(index, torch.Tensor):
        return None
    if index.shape not in ((rows,), (1, rows)):
        return None
    if index.device != device:
        return None
    if not _is_plain_npu_tensor(index, allowed_dtypes=_SUPPORTED_INDEX_DTYPES, require_contiguous=True):
        return None
    return index if index.ndim == 1 else index.view(rows)


def _validate_ln_mod_select01(
    x: object,
    shift0: object,
    scale0: object,
    gate0: object,
    shift1: object,
    scale1: object,
    gate1: object,
    index: object,
    eps: float = 1e-6,
    *,
    min_rows: int = _MIN_LN_MOD_SELECT01_ROWS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None or not _has_npu_triton_backend():
        return None
    if not _is_valid_eps(eps):
        return None
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        return None
    rows, dim = x.shape
    if rows < min_rows or dim <= 0 or dim % 16 != 0:
        return None
    if not _is_plain_npu_tensor(x, allowed_dtypes=_SUPPORTED_LN_DTYPES, require_contiguous=True):
        return None
    sh0 = _as_1d_mod_vec(shift0, dim, x.device, x.dtype)
    sc0 = _as_1d_mod_vec(scale0, dim, x.device, x.dtype)
    gt0 = _as_1d_mod_vec(gate0, dim, x.device, x.dtype)
    sh1 = _as_1d_mod_vec(shift1, dim, x.device, x.dtype)
    sc1 = _as_1d_mod_vec(scale1, dim, x.device, x.dtype)
    gt1 = _as_1d_mod_vec(gate1, dim, x.device, x.dtype)
    idx = _as_1d_index(index, rows, x.device)
    if any(v is None for v in (sh0, sc0, gt0, sh1, sc1, gt1, idx)):
        return None
    block_n = _choose_ln_block_n(dim)
    if _is_stream_capturing(x.device) and _ln_s01_spec_key(x, sh0, sc0, gt0, sh1, sc1, gt1, idx, dim, block_n) not in _WARMED_SPECS:
        return None
    return sh0, sc0, gt0, sh1, sc1, gt1, idx, block_n


def can_use_qwen_image_layernorm_modulate_select01(
    x: object,
    shift0: object,
    scale0: object,
    gate0: object,
    shift1: object,
    scale1: object,
    gate1: object,
    index: object,
    eps: float = 1e-6,
    *,
    min_rows: int = _MIN_LN_MOD_SELECT01_ROWS,
) -> bool:
    return _validate_ln_mod_select01(x, shift0, scale0, gate0, shift1, scale1, gate1, index, eps=eps, min_rows=min_rows) is not None


def _launch_qwen_image_ln_mod_select01(
    x: torch.Tensor,
    sh0: torch.Tensor,
    sc0: torch.Tensor,
    gt0: torch.Tensor,
    sh1: torch.Tensor,
    sc1: torch.Tensor,
    gt1: torch.Tensor,
    idx: torch.Tensor,
    block_n: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, dim = x.shape
    num_tiles = triton.cdiv(dim, block_n)
    num_vc = _get_num_vectorcore(x.device)
    grid = min(rows, max(1, num_vc * 2), _MAX_GRID)
    out = torch.empty_like(x)
    gate_out = torch.empty_like(x)
    dev_idx = _npu_device_index(x.device)
    capturing = _is_stream_capturing(x.device)
    with torch.npu.device(dev_idx):
        _qwen_image_ln_mod_select01_npu_kernel[(grid,)](
            x,
            sh0,
            sc0,
            gt0,
            sh1,
            sc1,
            gt1,
            idx,
            out,
            gate_out,
            rows,
            float(eps),
            DIM=dim,
            BLOCK_N=block_n,
            NUM_TILES=num_tiles,
        )
    if not capturing:
        _WARMED_SPECS.add(_ln_s01_spec_key(x, sh0, sc0, gt0, sh1, sc1, gt1, idx, dim, block_n))
    return out, gate_out


def qwen_image_layernorm_modulate_select01(
    x: torch.Tensor,
    shift0: torch.Tensor,
    scale0: torch.Tensor,
    gate0: torch.Tensor,
    shift1: torch.Tensor,
    scale1: torch.Tensor,
    gate1: torch.Tensor,
    index: torch.Tensor,
    eps: float = 1e-6,
    *,
    min_rows: int = _MIN_LN_MOD_SELECT01_ROWS,
) -> tuple[torch.Tensor, torch.Tensor]:
    validated = _validate_ln_mod_select01(x, shift0, scale0, gate0, shift1, scale1, gate1, index, eps=eps, min_rows=min_rows)
    if validated is None:
        raise ValueError("Unsupported inputs for Ascend NPU Qwen-Image LayerNorm+Modulate select01 kernel.")
    sh0, sc0, gt0, sh1, sc1, gt1, idx, block_n = validated
    return _launch_qwen_image_ln_mod_select01(x, sh0, sc0, gt0, sh1, sc1, gt1, idx, block_n, eps)


def _is_plain_qwen_rms_norm_module(norm_mod: object, x_dtype: torch.dtype) -> tuple[torch.Tensor, float] | None:
    if norm_mod is None or "apply" in vars(norm_mod):
        return None
    if type(norm_mod).__name__ not in ("RMSWeight", "NpuRmsNormWeight", "RMSWeightNative"):
        return None
    if getattr(norm_mod, "has_lora_branch", False) or getattr(norm_mod, "has_diff", False) or getattr(norm_mod, "lora_weight", None) is not None or getattr(norm_mod, "weight_diff", None) is not None:
        return None
    sensitive_dtype = getattr(norm_mod, "sensitive_layer_dtype", None)
    infer_dtype = getattr(norm_mod, "infer_dtype", None)
    if sensitive_dtype is not None and infer_dtype is not None and sensitive_dtype != infer_dtype:
        return None
    weight = getattr(norm_mod, "weight", None)
    eps = getattr(norm_mod, "eps", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype != x_dtype:
        return None
    if not _is_valid_eps(eps):
        return None
    return weight, float(eps)


def _is_plain_interleaved_fp32_rope(rope_mod: object) -> bool:
    if rope_mod is None or "apply" in vars(rope_mod) or "apply_single" in vars(rope_mod):
        return False
    if type(rope_mod).__name__ not in ("TorchRealRope", "TorchComplexRope"):
        return False
    return getattr(rope_mod, "layout", None) == "interleaved" and getattr(rope_mod, "compute_dtype", None) == torch.float32


def _is_plain_qwen_ln_module(norm_mod: object, x_dtype: torch.dtype) -> float | None:
    if norm_mod is None or "apply" in vars(norm_mod):
        return None
    if type(norm_mod).__name__ not in ("LNWeight", "NpuLayerNormWeight"):
        return None
    if getattr(norm_mod, "weight", None) is not None or getattr(norm_mod, "bias", None) is not None:
        return None
    if getattr(norm_mod, "has_diff", False) or getattr(norm_mod, "has_lora_branch", False) or hasattr(norm_mod, "_kernel"):
        return None
    sensitive_dtype = getattr(norm_mod, "sensitive_layer_dtype", None)
    infer_dtype = getattr(norm_mod, "infer_dtype", None)
    if sensitive_dtype is not None and infer_dtype is not None and sensitive_dtype != infer_dtype and x_dtype != infer_dtype:
        return None
    eps = getattr(norm_mod, "eps", None)
    if not _is_valid_eps(eps):
        return None
    return float(eps)


def try_fused_qk_rmsnorm_rope(
    norm_q: object,
    norm_k: object,
    rope: object,
    q: torch.Tensor,
    k: torch.Tensor,
    freqs: object,
    positions: object = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if positions is not None or not isinstance(q, torch.Tensor):
        return None
    if not _is_plain_interleaved_fp32_rope(rope):
        return None
    nq = _is_plain_qwen_rms_norm_module(norm_q, q.dtype)
    nk = _is_plain_qwen_rms_norm_module(norm_k, q.dtype)
    if nq is None or nk is None:
        return None
    w_q, eps_q = nq
    w_k, eps_k = nk
    if eps_q != eps_k:
        return None
    validated = _validate_qk_rmsnorm_rope(q, k, w_q, w_k, freqs, eps=eps_q)
    if validated is None:
        return None
    cos, sin, cos_rs, sin_rs, bh = validated
    return _launch_qwen_image_qk_rmsnorm_rope(q, k, w_q, w_k, cos, sin, cos_rs, sin_rs, bh, eps_q)


def try_fused_layernorm_modulate_select01(
    norm_mod: object,
    x: torch.Tensor,
    mod_params: torch.Tensor,
    index: object,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if index is None or not isinstance(x, torch.Tensor) or not isinstance(mod_params, torch.Tensor):
        return None
    eps = _is_plain_qwen_ln_module(norm_mod, x.dtype)
    if eps is None:
        return None
    if mod_params.ndim != 2 or mod_params.shape[0] != 2 or mod_params.shape[1] != 3 * x.shape[-1]:
        return None
    shift, scale, gate = mod_params.chunk(3, dim=-1)
    validated = _validate_ln_mod_select01(
        x,
        shift[0],
        scale[0],
        gate[0],
        shift[1],
        scale[1],
        gate[1],
        index,
        eps=eps,
    )
    if validated is None:
        return None
    sh0, sc0, gt0, sh1, sc1, gt1, idx, block_n = validated
    return _launch_qwen_image_ln_mod_select01(x, sh0, sc0, gt0, sh1, sc1, gt1, idx, block_n, eps)
