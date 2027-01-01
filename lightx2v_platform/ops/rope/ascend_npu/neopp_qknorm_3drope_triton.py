"""Persistent, gather-free Ascend NPU Triton backend for NeoPP dual-RMSNorm + 3D Neox-RoPE."""

from __future__ import annotations

import functools

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import torch_npu
except ImportError:
    torch_npu = None

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

# Plain ND ACL storage formats safe for raw Triton pointer arithmetic.
_ACL_PLAIN_ND_FORMATS = frozenset({0, 2, 30})
_SUPPORTED_COS_SIN_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)


def _is_plain_npu_nd(tensor: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return torch_npu.get_npu_format(tensor) in _ACL_PLAIN_ND_FORMATS


@functools.lru_cache(maxsize=1)
def _has_npu_triton_backend() -> bool:
    if triton is None:
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
    except Exception:
        return False
    return getattr(target, "backend", None) == "npu"


@functools.lru_cache(maxsize=8)
def _npu_vector_core_count(device_index: int) -> int:
    props = torch.npu.get_device_properties(device_index)
    cube = getattr(props, "cube_core_num", 0)
    if cube and cube > 0:
        return int(cube) * 2
    return 40


def _squeeze_cos_sin(t: torch.Tensor, seq: int, width: int) -> tuple[torch.Tensor, int] | None:
    if t.ndim == 3:
        if t.shape[0] != 1:
            return None
        t = t.squeeze(0)
    if t.ndim != 2 or t.shape != (seq, width) or t.stride(-1) != 1:
        return None
    return t, t.stride(0)


def _extract_norm_weight_and_eps(norm) -> tuple[torch.Tensor | None, float | None]:
    if norm is None or getattr(norm, "bias", None) is not None:
        return None, None
    sens = getattr(norm, "sensitive_layer_dtype", None)
    infer = getattr(norm, "infer_dtype", None)
    if sens is not None and infer is not None and sens != infer:
        return None, None
    getter = getattr(norm, "_get_actual_weight", None)
    weight = getter() if callable(getter) else getattr(norm, "weight", None)
    eps = getattr(norm, "eps", None)
    if not isinstance(eps, (int, float)):
        return None, None
    return weight, float(eps)


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "seq_len",
            "cos_t_s0",
            "sin_t_s0",
            "cos_h_s0",
            "sin_h_s0",
            "cos_w_s0",
            "sin_w_s0",
            "num_programs",
        ]
    )
    def _neopp_qk_norm_3drope_npu_kernel(
        q_ptr,
        k_ptr,
        w_qt_ptr,
        w_qhw_ptr,
        w_kt_ptr,
        w_khw_ptr,
        cos_t_ptr,
        sin_t_ptr,
        cos_h_ptr,
        sin_h_ptr,
        cos_w_ptr,
        sin_w_ptr,
        seq_len,
        cos_t_s0,
        sin_t_s0,
        cos_h_s0,
        sin_h_s0,
        cos_w_s0,
        sin_w_s0,
        Q_HEADS: tl.constexpr,
        K_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF: tl.constexpr,
        QUARTER: tl.constexpr,
        EIGHTH: tl.constexpr,
        BLOCK_QH: tl.constexpr,
        BLOCK_KH: tl.constexpr,
        EPS: tl.constexpr,
        HF_BF16: tl.constexpr,
        num_programs,
    ):
        """Persistent token-looped, gather-free 2D head-tiled dual-RMSNorm + 3D Neox-RoPE.

        Loads all 4 RMSNorm weights once per persistent program into UB and
        reuses per-token ``(cos_t, sin_t, cos_h, sin_h, cos_w, sin_w)`` across
        all Q and K heads via contiguous 2D ``[BLOCK_H, QUARTER/EIGHTH]``
        vector operations (exact 32B-aligned for ``head_dim=128``).
        """
        pid = tl.program_id(0).to(tl.int64)
        seq64 = seq_len.to(tl.int64)
        ct_s0 = cos_t_s0.to(tl.int64)
        st_s0 = sin_t_s0.to(tl.int64)
        ch_s0 = cos_h_s0.to(tl.int64)
        sh_s0 = sin_h_s0.to(tl.int64)
        cw_s0 = cos_w_s0.to(tl.int64)
        sw_s0 = sin_w_s0.to(tl.int64)

        offs_q = tl.arange(0, QUARTER)
        offs_e = tl.arange(0, EIGHTH)
        offs_qh = tl.arange(0, BLOCK_QH)
        offs_kh = tl.arange(0, BLOCK_KH)

        wqt1 = tl.load(w_qt_ptr + offs_q).to(tl.float32)
        wqt2 = tl.load(w_qt_ptr + QUARTER + offs_q).to(tl.float32)
        wqh1 = tl.load(w_qhw_ptr + offs_e).to(tl.float32)
        wqh2 = tl.load(w_qhw_ptr + EIGHTH + offs_e).to(tl.float32)
        wqw1 = tl.load(w_qhw_ptr + QUARTER + offs_e).to(tl.float32)
        wqw2 = tl.load(w_qhw_ptr + QUARTER + EIGHTH + offs_e).to(tl.float32)

        wkt1 = tl.load(w_kt_ptr + offs_q).to(tl.float32)
        wkt2 = tl.load(w_kt_ptr + QUARTER + offs_q).to(tl.float32)
        wkh1 = tl.load(w_khw_ptr + offs_e).to(tl.float32)
        wkh2 = tl.load(w_khw_ptr + EIGHTH + offs_e).to(tl.float32)
        wkw1 = tl.load(w_khw_ptr + QUARTER + offs_e).to(tl.float32)
        wkw2 = tl.load(w_khw_ptr + QUARTER + EIGHTH + offs_e).to(tl.float32)

        s = pid
        while s < seq64:
            c_t = tl.load(cos_t_ptr + s * ct_s0 + offs_q).to(tl.float32)
            s_t = tl.load(sin_t_ptr + s * st_s0 + offs_q).to(tl.float32)
            c_h = tl.load(cos_h_ptr + s * ch_s0 + offs_e).to(tl.float32)
            s_h = tl.load(sin_h_ptr + s * sh_s0 + offs_e).to(tl.float32)
            c_w = tl.load(cos_w_ptr + s * cw_s0 + offs_e).to(tl.float32)
            s_w = tl.load(sin_w_ptr + s * sw_s0 + offs_e).to(tl.float32)

            for h0 in tl.static_range(0, Q_HEADS, BLOCK_QH):
                h = h0 + offs_qh
                hm2 = (h < Q_HEADS)[:, None]
                base = (s * Q_HEADS + h[:, None].to(tl.int64)) * HEAD_DIM

                xt1 = tl.load(q_ptr + base + offs_q[None, :], mask=hm2, other=0.0).to(tl.float32)
                xt2 = tl.load(q_ptr + base + QUARTER + offs_q[None, :], mask=hm2, other=0.0).to(tl.float32)
                var_t = (tl.sum(xt1 * xt1, axis=1) + tl.sum(xt2 * xt2, axis=1)) * (1.0 / HALF) + EPS
                irms_t = tl.rsqrt(var_t)[:, None]
                xt1 = ((xt1 * irms_t).to(tl.bfloat16).to(tl.float32) * wqt1[None, :]).to(tl.bfloat16).to(tl.float32)
                xt2 = ((xt2 * irms_t).to(tl.bfloat16).to(tl.float32) * wqt2[None, :]).to(tl.bfloat16).to(tl.float32)
                if HF_BF16:
                    new_xt1 = ((xt1 * c_t[None, :]).to(tl.bfloat16).to(tl.float32) - (xt2 * s_t[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                    new_xt2 = ((xt2 * c_t[None, :]).to(tl.bfloat16).to(tl.float32) + (xt1 * s_t[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                else:
                    new_xt1 = (xt1 * c_t[None, :] - xt2 * s_t[None, :]).to(tl.bfloat16)
                    new_xt2 = (xt2 * c_t[None, :] + xt1 * s_t[None, :]).to(tl.bfloat16)

                xh1 = tl.load(q_ptr + base + HALF + offs_e[None, :], mask=hm2, other=0.0).to(tl.float32)
                xh2 = tl.load(q_ptr + base + HALF + EIGHTH + offs_e[None, :], mask=hm2, other=0.0).to(tl.float32)
                xw1 = tl.load(q_ptr + base + HALF + QUARTER + offs_e[None, :], mask=hm2, other=0.0).to(tl.float32)
                xw2 = tl.load(q_ptr + base + HALF + QUARTER + EIGHTH + offs_e[None, :], mask=hm2, other=0.0).to(tl.float32)
                var_hw = (tl.sum(xh1 * xh1, axis=1) + tl.sum(xh2 * xh2, axis=1) + tl.sum(xw1 * xw1, axis=1) + tl.sum(xw2 * xw2, axis=1)) * (1.0 / HALF) + EPS
                irms_hw = tl.rsqrt(var_hw)[:, None]
                xh1 = ((xh1 * irms_hw).to(tl.bfloat16).to(tl.float32) * wqh1[None, :]).to(tl.bfloat16).to(tl.float32)
                xh2 = ((xh2 * irms_hw).to(tl.bfloat16).to(tl.float32) * wqh2[None, :]).to(tl.bfloat16).to(tl.float32)
                xw1 = ((xw1 * irms_hw).to(tl.bfloat16).to(tl.float32) * wqw1[None, :]).to(tl.bfloat16).to(tl.float32)
                xw2 = ((xw2 * irms_hw).to(tl.bfloat16).to(tl.float32) * wqw2[None, :]).to(tl.bfloat16).to(tl.float32)
                if HF_BF16:
                    new_xh1 = ((xh1 * c_h[None, :]).to(tl.bfloat16).to(tl.float32) - (xh2 * s_h[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                    new_xh2 = ((xh2 * c_h[None, :]).to(tl.bfloat16).to(tl.float32) + (xh1 * s_h[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                    new_xw1 = ((xw1 * c_w[None, :]).to(tl.bfloat16).to(tl.float32) - (xw2 * s_w[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                    new_xw2 = ((xw2 * c_w[None, :]).to(tl.bfloat16).to(tl.float32) + (xw1 * s_w[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                else:
                    new_xh1 = (xh1 * c_h[None, :] - xh2 * s_h[None, :]).to(tl.bfloat16)
                    new_xh2 = (xh2 * c_h[None, :] + xh1 * s_h[None, :]).to(tl.bfloat16)
                    new_xw1 = (xw1 * c_w[None, :] - xw2 * s_w[None, :]).to(tl.bfloat16)
                    new_xw2 = (xw2 * c_w[None, :] + xw1 * s_w[None, :]).to(tl.bfloat16)

                tl.store(q_ptr + base + offs_q[None, :], new_xt1, mask=hm2)
                tl.store(q_ptr + base + QUARTER + offs_q[None, :], new_xt2, mask=hm2)
                tl.store(q_ptr + base + HALF + offs_e[None, :], new_xh1, mask=hm2)
                tl.store(q_ptr + base + HALF + EIGHTH + offs_e[None, :], new_xh2, mask=hm2)
                tl.store(q_ptr + base + HALF + QUARTER + offs_e[None, :], new_xw1, mask=hm2)
                tl.store(q_ptr + base + HALF + QUARTER + EIGHTH + offs_e[None, :], new_xw2, mask=hm2)

            for h0 in tl.static_range(0, K_HEADS, BLOCK_KH):
                h = h0 + offs_kh
                hm2 = (h < K_HEADS)[:, None]
                base = (s * K_HEADS + h[:, None].to(tl.int64)) * HEAD_DIM

                xt1 = tl.load(k_ptr + base + offs_q[None, :], mask=hm2, other=0.0).to(tl.float32)
                xt2 = tl.load(k_ptr + base + QUARTER + offs_q[None, :], mask=hm2, other=0.0).to(tl.float32)
                var_t = (tl.sum(xt1 * xt1, axis=1) + tl.sum(xt2 * xt2, axis=1)) * (1.0 / HALF) + EPS
                irms_t = tl.rsqrt(var_t)[:, None]
                xt1 = ((xt1 * irms_t).to(tl.bfloat16).to(tl.float32) * wkt1[None, :]).to(tl.bfloat16).to(tl.float32)
                xt2 = ((xt2 * irms_t).to(tl.bfloat16).to(tl.float32) * wkt2[None, :]).to(tl.bfloat16).to(tl.float32)
                if HF_BF16:
                    new_xt1 = ((xt1 * c_t[None, :]).to(tl.bfloat16).to(tl.float32) - (xt2 * s_t[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                    new_xt2 = ((xt2 * c_t[None, :]).to(tl.bfloat16).to(tl.float32) + (xt1 * s_t[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                else:
                    new_xt1 = (xt1 * c_t[None, :] - xt2 * s_t[None, :]).to(tl.bfloat16)
                    new_xt2 = (xt2 * c_t[None, :] + xt1 * s_t[None, :]).to(tl.bfloat16)

                xh1 = tl.load(k_ptr + base + HALF + offs_e[None, :], mask=hm2, other=0.0).to(tl.float32)
                xh2 = tl.load(k_ptr + base + HALF + EIGHTH + offs_e[None, :], mask=hm2, other=0.0).to(tl.float32)
                xw1 = tl.load(k_ptr + base + HALF + QUARTER + offs_e[None, :], mask=hm2, other=0.0).to(tl.float32)
                xw2 = tl.load(k_ptr + base + HALF + QUARTER + EIGHTH + offs_e[None, :], mask=hm2, other=0.0).to(tl.float32)
                var_hw = (tl.sum(xh1 * xh1, axis=1) + tl.sum(xh2 * xh2, axis=1) + tl.sum(xw1 * xw1, axis=1) + tl.sum(xw2 * xw2, axis=1)) * (1.0 / HALF) + EPS
                irms_hw = tl.rsqrt(var_hw)[:, None]
                xh1 = ((xh1 * irms_hw).to(tl.bfloat16).to(tl.float32) * wkh1[None, :]).to(tl.bfloat16).to(tl.float32)
                xh2 = ((xh2 * irms_hw).to(tl.bfloat16).to(tl.float32) * wkh2[None, :]).to(tl.bfloat16).to(tl.float32)
                xw1 = ((xw1 * irms_hw).to(tl.bfloat16).to(tl.float32) * wkw1[None, :]).to(tl.bfloat16).to(tl.float32)
                xw2 = ((xw2 * irms_hw).to(tl.bfloat16).to(tl.float32) * wkw2[None, :]).to(tl.bfloat16).to(tl.float32)
                if HF_BF16:
                    new_xh1 = ((xh1 * c_h[None, :]).to(tl.bfloat16).to(tl.float32) - (xh2 * s_h[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                    new_xh2 = ((xh2 * c_h[None, :]).to(tl.bfloat16).to(tl.float32) + (xh1 * s_h[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                    new_xw1 = ((xw1 * c_w[None, :]).to(tl.bfloat16).to(tl.float32) - (xw2 * s_w[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                    new_xw2 = ((xw2 * c_w[None, :]).to(tl.bfloat16).to(tl.float32) + (xw1 * s_w[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                else:
                    new_xh1 = (xh1 * c_h[None, :] - xh2 * s_h[None, :]).to(tl.bfloat16)
                    new_xh2 = (xh2 * c_h[None, :] + xh1 * s_h[None, :]).to(tl.bfloat16)
                    new_xw1 = (xw1 * c_w[None, :] - xw2 * s_w[None, :]).to(tl.bfloat16)
                    new_xw2 = (xw2 * c_w[None, :] + xw1 * s_w[None, :]).to(tl.bfloat16)

                tl.store(k_ptr + base + offs_q[None, :], new_xt1, mask=hm2)
                tl.store(k_ptr + base + QUARTER + offs_q[None, :], new_xt2, mask=hm2)
                tl.store(k_ptr + base + HALF + offs_e[None, :], new_xh1, mask=hm2)
                tl.store(k_ptr + base + HALF + EIGHTH + offs_e[None, :], new_xh2, mask=hm2)
                tl.store(k_ptr + base + HALF + QUARTER + offs_e[None, :], new_xw1, mask=hm2)
                tl.store(k_ptr + base + HALF + QUARTER + EIGHTH + offs_e[None, :], new_xw2, mask=hm2)

            s += num_programs


def can_use_fused_qk_norm_3drope_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    w_qt: torch.Tensor,
    w_qhw: torch.Tensor,
    w_kt: torch.Tensor,
    w_khw: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    *,
    hf_generation_bf16: bool = False,
) -> bool:
    if triton is None or torch_npu is None or torch.compiler.is_compiling():
        return False
    if not _has_npu_triton_backend():
        return False
    if _get_current_dispatch_mode() is not None:
        return False

    tensors = (q, k, w_qt, w_qhw, w_kt, w_khw, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w)
    if any(type(t) not in _PLAIN_TENSORS for t in tensors):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False

    dev = q.device
    if dev.type != "npu" or any(t.device != dev for t in tensors):
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        return False
    if any(w.dtype != torch.bfloat16 or w.ndim != 1 or not w.is_contiguous() for w in (w_qt, w_qhw, w_kt, w_khw)):
        return False

    if q.ndim != 3 or k.ndim != 3 or not q.is_contiguous() or not k.is_contiguous():
        return False
    seq, num_heads, head_dim = q.shape
    if seq <= 0 or num_heads <= 0 or k.shape[0] != seq or k.shape[1] <= 0 or k.shape[2] != head_dim:
        return False
    if head_dim < 64 or head_dim > 256 or (head_dim & (head_dim - 1)) != 0:
        return False

    half = head_dim // 2
    quarter = head_dim // 4
    if any(w.shape[0] != half for w in (w_qt, w_qhw, w_kt, w_khw)):
        return False

    allowed_cs_dtypes = (torch.bfloat16,) if hf_generation_bf16 else _SUPPORTED_COS_SIN_DTYPES
    for cs, expected_w in ((cos_t, half), (sin_t, half), (cos_h, quarter), (sin_h, quarter), (cos_w, quarter), (sin_w, quarter)):
        if cs.dtype not in allowed_cs_dtypes:
            return False
        if _squeeze_cos_sin(cs, seq, expected_w) is None:
            return False

    if any(not _is_plain_npu_nd(t) for t in tensors):
        return False
    return True


def _launch_fused_qk_norm_3drope_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    w_qt: torch.Tensor,
    w_qhw: torch.Tensor,
    w_kt: torch.Tensor,
    w_khw: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    *,
    eps: float = 1e-6,
    hf_generation_bf16: bool = False,
) -> None:
    seq, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    half = head_dim // 2
    quarter = head_dim // 4
    eighth = head_dim // 8

    ct, ct_s0 = _squeeze_cos_sin(cos_t, seq, half)
    st, st_s0 = _squeeze_cos_sin(sin_t, seq, half)
    ch, ch_s0 = _squeeze_cos_sin(cos_h, seq, quarter)
    sh, sh_s0 = _squeeze_cos_sin(sin_h, seq, quarter)
    cw, cw_s0 = _squeeze_cos_sin(cos_w, seq, quarter)
    sw, sw_s0 = _squeeze_cos_sin(sin_w, seq, quarter)

    block_qh = min(32, max(4, triton.next_power_of_2(num_heads)))
    block_kh = min(32, max(4, triton.next_power_of_2(num_kv_heads)))
    num_cores = _npu_vector_core_count(q.device.index or 0)
    grid = min(num_cores, seq)

    with torch.npu.device(q.device):
        _neopp_qk_norm_3drope_npu_kernel[(grid,)](
            q,
            k,
            w_qt,
            w_qhw,
            w_kt,
            w_khw,
            ct,
            st,
            ch,
            sh,
            cw,
            sw,
            seq,
            ct_s0,
            st_s0,
            ch_s0,
            sh_s0,
            cw_s0,
            sw_s0,
            Q_HEADS=num_heads,
            K_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            HALF=half,
            QUARTER=quarter,
            EIGHTH=eighth,
            BLOCK_QH=block_qh,
            BLOCK_KH=block_kh,
            EPS=float(eps),
            HF_BF16=bool(hf_generation_bf16),
            num_programs=grid,
        )


def fused_qk_norm_3drope(
    q: torch.Tensor,
    k: torch.Tensor,
    w_qt: torch.Tensor,
    w_qhw: torch.Tensor,
    w_kt: torch.Tensor,
    w_khw: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    eps: float = 1e-6,
    *,
    hf_generation_bf16: bool = False,
) -> None:
    if not can_use_fused_qk_norm_3drope_npu(q, k, w_qt, w_qhw, w_kt, w_khw, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w, hf_generation_bf16=hf_generation_bf16):
        raise ValueError("Unsupported inputs for Ascend NPU fused_qk_norm_3drope")
    _launch_fused_qk_norm_3drope_npu(
        q,
        k,
        w_qt,
        w_qhw,
        w_kt,
        w_khw,
        cos_t,
        sin_t,
        cos_h,
        sin_h,
        cos_w,
        sin_w,
        eps=eps,
        hf_generation_bf16=hf_generation_bf16,
    )


def try_fused_qk_norm_3drope(
    q: torch.Tensor,
    k: torch.Tensor,
    w_qt: torch.Tensor,
    w_qhw: torch.Tensor,
    w_kt: torch.Tensor,
    w_khw: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    eps: float = 1e-6,
    *,
    hf_generation_bf16: bool = False,
) -> bool:
    if not can_use_fused_qk_norm_3drope_npu(q, k, w_qt, w_qhw, w_kt, w_khw, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w, hf_generation_bf16=hf_generation_bf16):
        return False
    _launch_fused_qk_norm_3drope_npu(
        q,
        k,
        w_qt,
        w_qhw,
        w_kt,
        w_khw,
        cos_t,
        sin_t,
        cos_h,
        sin_h,
        cos_w,
        sin_w,
        eps=eps,
        hf_generation_bf16=hf_generation_bf16,
    )
    return True


def try_fused_qk_norm_3drope_from_norms(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm_t,
    q_norm_hw,
    k_norm_t,
    k_norm_hw,
    cos_sin,
    *,
    hf_generation_bf16: bool = False,
) -> bool:
    """In-place fused dual-RMSNorm + 3D Neox-RoPE directly from NeoPP's 4 norm modules."""
    w_qt, eps_qt = _extract_norm_weight_and_eps(q_norm_t)
    w_qhw, eps_qhw = _extract_norm_weight_and_eps(q_norm_hw)
    w_kt, eps_kt = _extract_norm_weight_and_eps(k_norm_t)
    w_khw, eps_khw = _extract_norm_weight_and_eps(k_norm_hw)
    if w_qt is None or w_qhw is None or w_kt is None or w_khw is None:
        return False
    if not (eps_qt == eps_qhw == eps_kt == eps_khw):
        return False
    cos_t, sin_t, cos_h, sin_h, cos_w, sin_w = cos_sin
    return try_fused_qk_norm_3drope(
        q,
        k,
        w_qt,
        w_qhw,
        w_kt,
        w_khw,
        cos_t,
        sin_t,
        cos_h,
        sin_h,
        cos_w,
        sin_w,
        eps=eps_qt,
        hf_generation_bf16=hf_generation_bf16,
    )
