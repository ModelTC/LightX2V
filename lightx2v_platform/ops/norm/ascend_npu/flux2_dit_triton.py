"""Persistent Ascend NPU Triton kernels for FLUX.2 DiT blocks.

Provides:
- ``flux2_swiglu`` / ``try_fused_swiglu``: ``F.silu(x1) * x2`` on ``(S, 2*N)`` (bit-exact in BF16/FP16)
- ``flux2_swiglu_cat`` / ``try_fused_swiglu_cat``: ``cat([attn_out, F.silu(m1) * m2], dim=-1)`` (bit-exact in BF16/FP16)
- ``flux2_layernorm_modulate`` / ``try_fused_layernorm_modulate``: Chan's parallel Welford
  ``LayerNorm(x, eps) * (1 + scale) + shift`` (``elementwise_affine=False``)
- ``flux2_gated_residual_layernorm_modulate`` / ``try_fused_gated_residual_layernorm_modulate``:
  fused ``res = x + gate * update`` (bit-exact in BF16/FP16) + ``LayerNorm(res, eps) * (1 + scale) + shift``
"""

from __future__ import annotations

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


_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})  # ACL_FORMAT_NCHW, ACL_FORMAT_ND, ACL_FORMAT_NCDHW
_MAX_GRID = 65535
_MIN_LN_ROWS = 1024
_A2_MIN_GRES_ROWS = 6144
_SWIGLU_BLOCK_N = 2048

_HAS_NPU_TRITON: bool | None = None
_NUM_VECTORCORE_CACHE: dict[int, int] = {}
_IS_ASCEND_950_CACHE: dict[int, bool] = {}
_WARMED_SPECS: set[tuple] = set()


def _has_npu_triton_backend() -> bool:
    global _HAS_NPU_TRITON
    if _HAS_NPU_TRITON is not None:
        return _HAS_NPU_TRITON
    if triton is None or torch_npu is None or not hasattr(torch, "npu") or not torch.npu.is_available():
        _HAS_NPU_TRITON = False
        return False
    try:
        backend = triton.runtime.driver.active.get_current_target().backend
        _HAS_NPU_TRITON = backend == "npu"
    except Exception:
        _HAS_NPU_TRITON = False
    return _HAS_NPU_TRITON


def _npu_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def _is_ascend_950(device: torch.device) -> bool:
    dev_idx = _npu_device_index(device)
    cached = _IS_ASCEND_950_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        name = torch.npu.get_device_name(dev_idx)
        res = isinstance(name, str) and "950" in name
    except Exception:
        res = False
    _IS_ASCEND_950_CACHE[dev_idx] = res
    return res


def _get_num_vectorcore(device: torch.device) -> int:
    dev_idx = _npu_device_index(device)
    cached = _NUM_VECTORCORE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    n_vc = 0
    try:
        utils = triton.runtime.driver.active.utils
        props = utils.get_device_properties(dev_idx)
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


def _is_plain_npu_tensor(t: object, *, require_contiguous: bool = True) -> bool:
    if type(t) not in (torch.Tensor, torch.nn.Parameter):
        return False
    if t.layout != torch.strided or t.is_nested:
        return False
    if t.device.type != "npu" or t.dtype not in _SUPPORTED_DTYPES:
        return False
    if t.numel() == 0 or t.is_neg() or t.is_conj():
        return False
    if torch.is_grad_enabled() and t.requires_grad:
        return False
    if require_contiguous:
        if not t.is_contiguous():
            return False
    else:
        if t.ndim == 0 or t.stride(-1) != 1:
            return False
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(t)) in _PLAIN_NPU_FORMATS


def _is_valid_1d_mod(t: object, dim: int, device: torch.device, dtype: torch.dtype) -> bool:
    if type(t) not in (torch.Tensor, torch.nn.Parameter):
        return False
    if t.layout != torch.strided or t.is_nested:
        return False
    if t.device != device or t.dtype != dtype:
        return False
    if t.numel() != dim or t.ndim not in (1, 2, 3) or t.shape[-1] != dim:
        return False
    if t.stride(-1) != 1 or t.is_neg() or t.is_conj():
        return False
    if torch.is_grad_enabled() and t.requires_grad:
        return False
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(t)) in _PLAIN_NPU_FORMATS


def _choose_ln_block_n(dim: int) -> int:
    if dim <= 1024:
        return max(16, triton.next_power_of_2(dim))
    if dim % 2048 == 0:
        return 2048
    return 1024


def _choose_swiglu_block_n(half_n: int) -> int:
    if half_n <= _SWIGLU_BLOCK_N:
        return max(16, triton.next_power_of_2(half_n))
    return _SWIGLU_BLOCK_N


if triton is not None:

    @triton.jit(do_not_specialize=["rows", "half_n", "x_row_stride", "out_row_stride", "n_tiles", "total_tasks"])
    def _flux2_swiglu_persistent_kernel(
        x_ptr,
        out_ptr,
        rows,
        half_n,
        x_row_stride,
        out_row_stride,
        n_tiles,
        total_tasks,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        stride_p = tl.num_programs(0)
        zero64 = tl.full((), 0, tl.int64)
        half_n64 = zero64 + half_n
        x_rs64 = zero64 + x_row_stride
        o_rs64 = zero64 + out_row_stride
        n_tiles64 = zero64 + n_tiles
        total64 = zero64 + total_tasks
        offs_n = tl.arange(0, BLOCK_N)
        offs_n64 = zero64 + offs_n

        task = zero64 + pid
        while task < total64:
            row = task // n_tiles64
            tile = task % n_tiles64
            col = tile * BLOCK_N + offs_n64
            mask = col < half_n64
            a = tl.load(x_ptr + row * x_rs64 + col, mask=mask, other=0.0)
            b = tl.load(x_ptr + row * x_rs64 + half_n64 + col, mask=mask, other=0.0)
            a_f32 = a.to(tl.float32)
            silu_a = (a_f32 * tl.sigmoid(a_f32)).to(a.dtype)
            out = silu_a * b
            tl.store(out_ptr + row * o_rs64 + col, out, mask=mask)
            task += stride_p

    @triton.jit(
        do_not_specialize=[
            "rows",
            "d_attn",
            "d_mlp",
            "attn_row_stride",
            "mlp_row_stride",
            "out_row_stride",
            "attn_tiles",
            "mlp_tiles",
            "total_attn_tasks",
            "total_mlp_tasks",
        ]
    )
    def _flux2_swiglu_cat_persistent_kernel(
        attn_ptr,
        mlp_ptr,
        out_ptr,
        rows,
        d_attn,
        d_mlp,
        attn_row_stride,
        mlp_row_stride,
        out_row_stride,
        attn_tiles,
        mlp_tiles,
        total_attn_tasks,
        total_mlp_tasks,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        stride_p = tl.num_programs(0)
        zero64 = tl.full((), 0, tl.int64)
        d_attn64 = zero64 + d_attn
        d_mlp64 = zero64 + d_mlp
        a_rs64 = zero64 + attn_row_stride
        m_rs64 = zero64 + mlp_row_stride
        o_rs64 = zero64 + out_row_stride
        a_tiles64 = zero64 + attn_tiles
        m_tiles64 = zero64 + mlp_tiles
        total_a64 = zero64 + total_attn_tasks
        total_m64 = zero64 + total_mlp_tasks
        offs_n64 = zero64 + tl.arange(0, BLOCK_N)

        # Phase 1: copy attn_out[:, :d_attn] -> out[:, :d_attn]
        task_a = zero64 + pid
        while task_a < total_a64:
            row = task_a // a_tiles64
            tile = task_a % a_tiles64
            col = tile * BLOCK_N + offs_n64
            mask = col < d_attn64
            v = tl.load(attn_ptr + row * a_rs64 + col, mask=mask, other=0.0)
            tl.store(out_ptr + row * o_rs64 + col, v, mask=mask)
            task_a += stride_p

        # Phase 2: compute bit-exact SwiGLU(mlp_hidden) -> out[:, d_attn:]
        task_m = zero64 + pid
        while task_m < total_m64:
            row = task_m // m_tiles64
            tile = task_m % m_tiles64
            col = tile * BLOCK_N + offs_n64
            mask = col < d_mlp64
            a = tl.load(mlp_ptr + row * m_rs64 + col, mask=mask, other=0.0)
            b = tl.load(mlp_ptr + row * m_rs64 + d_mlp64 + col, mask=mask, other=0.0)
            a_f32 = a.to(tl.float32)
            silu_a = (a_f32 * tl.sigmoid(a_f32)).to(a.dtype)
            out = silu_a * b
            tl.store(out_ptr + row * o_rs64 + d_attn64 + col, out, mask=mask)
            task_m += stride_p

    @triton.jit(do_not_specialize=["rows"])
    def _flux2_layernorm_modulate_persistent_kernel(
        x_ptr,
        scale_ptr,
        shift_ptr,
        out_ptr,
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
            # Pass 1: Chan's parallel Welford over hidden-dim tiles.
            mean = 0.0
            m2 = 0.0
            count = 0.0
            for ti in tl.static_range(0, NUM_TILES):
                col = ti * BLOCK_N + offs_n
                mask = col < DIM
                tile_n = BLOCK_N if (ti + 1) * BLOCK_N <= DIM else (DIM - ti * BLOCK_N)
                tile_nf = tile_n * 1.0
                xv = tl.load(x_ptr + row_base + ti * BLOCK_N + offs_n64, mask=mask, other=0.0).to(tl.float32)
                t_mean = tl.sum(xv, axis=0) / tile_nf
                t_diff = tl.where(mask, xv - t_mean, 0.0)
                t_m2 = tl.sum(t_diff * t_diff, axis=0)
                new_count = count + tile_nf
                delta = t_mean - mean
                mean = mean + delta * (tile_nf / new_count)
                m2 = m2 + t_m2 + delta * delta * (count * tile_nf / new_count)
                count = new_count

            rstd = tl.rsqrt(m2 * inv_dim + eps)

            # Pass 2: normalize and apply (1 + scale) + shift.
            for ti in tl.static_range(0, NUM_TILES):
                col = ti * BLOCK_N + offs_n
                mask = col < DIM
                col64 = ti * BLOCK_N + offs_n64
                x_raw = tl.load(x_ptr + row_base + col64, mask=mask, other=0.0)
                sc = tl.load(scale_ptr + col64, mask=mask, other=0.0).to(tl.float32)
                sh = tl.load(shift_ptr + col64, mask=mask, other=0.0).to(tl.float32)
                normed = ((x_raw.to(tl.float32) - mean) * rstd).to(x_raw.dtype)
                out = (normed.to(tl.float32) * (1.0 + sc) + sh).to(x_raw.dtype)
                tl.store(out_ptr + row_base + col64, out, mask=mask)

            row += stride_p

    @triton.jit(do_not_specialize=["rows"])
    def _flux2_gated_res_ln_mod_persistent_kernel(
        x_ptr,
        upd_ptr,
        gate_ptr,
        scale_ptr,
        shift_ptr,
        res_out_ptr,
        norm_out_ptr,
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
            # Pass 1: bit-exact residual = x + gate * update + store res_out + Chan's Welford.
            mean = 0.0
            m2 = 0.0
            count = 0.0
            for ti in tl.static_range(0, NUM_TILES):
                col = ti * BLOCK_N + offs_n
                mask = col < DIM
                col64 = ti * BLOCK_N + offs_n64
                tile_n = BLOCK_N if (ti + 1) * BLOCK_N <= DIM else (DIM - ti * BLOCK_N)
                tile_nf = tile_n * 1.0
                x_raw = tl.load(x_ptr + row_base + col64, mask=mask, other=0.0)
                u_raw = tl.load(upd_ptr + row_base + col64, mask=mask, other=0.0)
                g_raw = tl.load(gate_ptr + col64, mask=mask, other=0.0)
                prod = (g_raw.to(tl.float32) * u_raw.to(tl.float32)).to(x_raw.dtype)
                res_raw = (x_raw.to(tl.float32) + prod.to(tl.float32)).to(x_raw.dtype)
                tl.store(res_out_ptr + row_base + col64, res_raw, mask=mask)
                rv = res_raw.to(tl.float32)
                t_mean = tl.sum(rv, axis=0) / tile_nf
                t_diff = tl.where(mask, rv - t_mean, 0.0)
                t_m2 = tl.sum(t_diff * t_diff, axis=0)
                new_count = count + tile_nf
                delta = t_mean - mean
                mean = mean + delta * (tile_nf / new_count)
                m2 = m2 + t_m2 + delta * delta * (count * tile_nf / new_count)
                count = new_count

            rstd = tl.rsqrt(m2 * inv_dim + eps)

            # Pass 2: normalize res_out and apply (1 + scale) + shift.
            for ti in tl.static_range(0, NUM_TILES):
                col = ti * BLOCK_N + offs_n
                mask = col < DIM
                col64 = ti * BLOCK_N + offs_n64
                res_raw = tl.load(res_out_ptr + row_base + col64, mask=mask, other=0.0)
                sc = tl.load(scale_ptr + col64, mask=mask, other=0.0).to(tl.float32)
                sh = tl.load(shift_ptr + col64, mask=mask, other=0.0).to(tl.float32)
                normed = ((res_raw.to(tl.float32) - mean) * rstd).to(res_raw.dtype)
                out = (normed.to(tl.float32) * (1.0 + sc) + sh).to(res_raw.dtype)
                tl.store(norm_out_ptr + row_base + col64, out, mask=mask)

            row += stride_p


def _swiglu_spec_key(x: torch.Tensor, block_n: int) -> tuple:
    dev_idx = _npu_device_index(x.device)
    return (
        "swiglu",
        dev_idx,
        x.dtype,
        block_n,
        x.data_ptr() % 16 == 0,
        (x.stride(0) * x.element_size()) % 16 == 0,
    )


def _swiglu_cat_spec_key(attn_out: torch.Tensor, mlp_hidden: torch.Tensor, block_n: int) -> tuple:
    dev_idx = _npu_device_index(attn_out.device)
    return (
        "swiglu_cat",
        dev_idx,
        attn_out.dtype,
        block_n,
        attn_out.data_ptr() % 16 == 0,
        mlp_hidden.data_ptr() % 16 == 0,
        (attn_out.stride(0) * attn_out.element_size()) % 16 == 0,
        (mlp_hidden.stride(0) * mlp_hidden.element_size()) % 16 == 0,
    )


def _ln_spec_key(op: str, x: torch.Tensor, dim: int, block_n: int, *ptrs: torch.Tensor) -> tuple:
    dev_idx = _npu_device_index(x.device)
    return (
        op,
        dev_idx,
        x.dtype,
        dim,
        block_n,
        tuple(p.data_ptr() % 16 == 0 for p in (x, *ptrs)),
    )


def can_use_flux2_swiglu(x: object) -> bool:
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None or not _has_npu_triton_backend():
        return False
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] <= 0 or x.shape[1] % 2 != 0:
        return False
    if not _is_plain_npu_tensor(x, require_contiguous=False):
        return False
    block_n = _choose_swiglu_block_n(x.shape[1] // 2)
    if _is_stream_capturing(x.device) and _swiglu_spec_key(x, block_n) not in _WARMED_SPECS:
        return False
    return True


def _launch_flux2_swiglu(x: torch.Tensor) -> torch.Tensor:
    rows, total_n = x.shape
    half_n = total_n // 2
    block_n = _choose_swiglu_block_n(half_n)
    n_tiles = triton.cdiv(half_n, block_n)
    total_tasks = rows * n_tiles
    num_vc = _get_num_vectorcore(x.device)
    grid = min(total_tasks, max(1, num_vc * 4), _MAX_GRID)
    out = torch.empty((rows, half_n), device=x.device, dtype=x.dtype)
    dev_idx = _npu_device_index(x.device)
    with torch.npu.device(dev_idx):
        _flux2_swiglu_persistent_kernel[(grid,)](
            x,
            out,
            rows,
            half_n,
            x.stride(0),
            out.stride(0),
            n_tiles,
            total_tasks,
            BLOCK_N=block_n,
        )
    if not _is_stream_capturing(x.device):
        _WARMED_SPECS.add(_swiglu_spec_key(x, block_n))
    return out


def flux2_swiglu(x: torch.Tensor) -> torch.Tensor:
    if not can_use_flux2_swiglu(x):
        raise ValueError("Unsupported inputs for Ascend NPU FLUX.2 SwiGLU kernel.")
    return _launch_flux2_swiglu(x)


def try_fused_swiglu(x: object) -> torch.Tensor | None:
    if not can_use_flux2_swiglu(x):
        return None
    return _launch_flux2_swiglu(x)


def can_use_flux2_swiglu_cat(attn_out: object, mlp_hidden: object) -> bool:
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None or not _has_npu_triton_backend():
        return False
    if not (isinstance(attn_out, torch.Tensor) and isinstance(mlp_hidden, torch.Tensor)):
        return False
    if attn_out.ndim != 2 or mlp_hidden.ndim != 2:
        return False
    if attn_out.shape[0] <= 0 or attn_out.shape[0] != mlp_hidden.shape[0]:
        return False
    if attn_out.shape[1] <= 0 or mlp_hidden.shape[1] <= 0 or mlp_hidden.shape[1] % 2 != 0:
        return False
    if attn_out.device != mlp_hidden.device or attn_out.dtype != mlp_hidden.dtype:
        return False
    if not (_is_plain_npu_tensor(attn_out, require_contiguous=False) and _is_plain_npu_tensor(mlp_hidden, require_contiguous=False)):
        return False
    block_n = _choose_swiglu_block_n(max(attn_out.shape[1], mlp_hidden.shape[1] // 2))
    if _is_stream_capturing(attn_out.device) and _swiglu_cat_spec_key(attn_out, mlp_hidden, block_n) not in _WARMED_SPECS:
        return False
    return True


def _launch_flux2_swiglu_cat(attn_out: torch.Tensor, mlp_hidden: torch.Tensor) -> torch.Tensor:
    rows, d_attn = attn_out.shape
    d_mlp = mlp_hidden.shape[1] // 2
    block_n = _choose_swiglu_block_n(max(d_attn, d_mlp))
    attn_tiles = triton.cdiv(d_attn, block_n)
    mlp_tiles = triton.cdiv(d_mlp, block_n)
    total_attn = rows * attn_tiles
    total_mlp = rows * mlp_tiles
    num_vc = _get_num_vectorcore(attn_out.device)
    grid = min(max(total_attn, total_mlp), max(1, num_vc * 4), _MAX_GRID)
    out = torch.empty((rows, d_attn + d_mlp), device=attn_out.device, dtype=attn_out.dtype)
    dev_idx = _npu_device_index(attn_out.device)
    with torch.npu.device(dev_idx):
        _flux2_swiglu_cat_persistent_kernel[(grid,)](
            attn_out,
            mlp_hidden,
            out,
            rows,
            d_attn,
            d_mlp,
            attn_out.stride(0),
            mlp_hidden.stride(0),
            out.stride(0),
            attn_tiles,
            mlp_tiles,
            total_attn,
            total_mlp,
            BLOCK_N=block_n,
        )
    if not _is_stream_capturing(attn_out.device):
        _WARMED_SPECS.add(_swiglu_cat_spec_key(attn_out, mlp_hidden, block_n))
    return out


def flux2_swiglu_cat(attn_out: torch.Tensor, mlp_hidden: torch.Tensor) -> torch.Tensor:
    if not can_use_flux2_swiglu_cat(attn_out, mlp_hidden):
        raise ValueError("Unsupported inputs for Ascend NPU FLUX.2 SwiGLU+Cat kernel.")
    return _launch_flux2_swiglu_cat(attn_out, mlp_hidden)


def try_fused_swiglu_cat(attn_out: object, mlp_hidden: object) -> torch.Tensor | None:
    if not can_use_flux2_swiglu_cat(attn_out, mlp_hidden):
        return None
    return _launch_flux2_swiglu_cat(attn_out, mlp_hidden)


def _is_plain_flux2_ln_module(norm: object, x_dtype: torch.dtype) -> float | None:
    if norm is None or hasattr(norm, "_kernel"):
        return None
    if getattr(norm, "weight", None) is not None or getattr(norm, "bias", None) is not None:
        return None
    if getattr(norm, "has_lora_branch", False) or getattr(norm, "has_diff", False):
        return None
    infer_dtype = getattr(norm, "infer_dtype", None)
    sensitive_dtype = getattr(norm, "sensitive_layer_dtype", infer_dtype)
    if infer_dtype is not None and sensitive_dtype != infer_dtype and x_dtype != infer_dtype:
        return None
    eps = getattr(norm, "eps", None)
    if not isinstance(eps, (int, float)) or isinstance(eps, bool) or eps <= 0:
        return None
    return float(eps)


def can_use_flux2_layernorm_modulate(
    x: object,
    scale: object,
    shift: object,
    *,
    eps: float = 1e-5,
    min_rows: int = _MIN_LN_ROWS,
) -> bool:
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None or not _has_npu_triton_backend():
        return False
    if not isinstance(eps, (int, float)) or isinstance(eps, bool) or eps <= 0:
        return False
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        return False
    rows, dim = x.shape
    if rows < min_rows or dim <= 0 or dim % 16 != 0:
        return False
    if not _is_plain_npu_tensor(x, require_contiguous=True):
        return False
    if not (_is_valid_1d_mod(scale, dim, x.device, x.dtype) and _is_valid_1d_mod(shift, dim, x.device, x.dtype)):
        return False
    block_n = _choose_ln_block_n(dim)
    if _is_stream_capturing(x.device) and _ln_spec_key("lnmod", x, dim, block_n, scale, shift) not in _WARMED_SPECS:
        return False
    return True


def _launch_flux2_layernorm_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    rows, dim = x.shape
    block_n = _choose_ln_block_n(dim)
    num_tiles = triton.cdiv(dim, block_n)
    num_vc = _get_num_vectorcore(x.device)
    grid = min(rows, max(1, num_vc * 2), _MAX_GRID)
    out = torch.empty_like(x)
    dev_idx = _npu_device_index(x.device)
    with torch.npu.device(dev_idx):
        _flux2_layernorm_modulate_persistent_kernel[(grid,)](
            x,
            scale,
            shift,
            out,
            rows,
            float(eps),
            DIM=dim,
            BLOCK_N=block_n,
            NUM_TILES=num_tiles,
        )
    if not _is_stream_capturing(x.device):
        _WARMED_SPECS.add(_ln_spec_key("lnmod", x, dim, block_n, scale, shift))
    return out


def flux2_layernorm_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    eps: float = 1e-5,
    min_rows: int = 1,
) -> torch.Tensor:
    if not can_use_flux2_layernorm_modulate(x, scale, shift, eps=eps, min_rows=min_rows):
        raise ValueError("Unsupported inputs for Ascend NPU FLUX.2 LayerNorm+Modulate kernel.")
    return _launch_flux2_layernorm_modulate(x, scale, shift, eps)


def try_fused_layernorm_modulate(norm: object, x: object, scale: object, shift: object) -> torch.Tensor | None:
    if not isinstance(x, torch.Tensor):
        return None
    eps = _is_plain_flux2_ln_module(norm, x.dtype)
    if eps is None:
        return None
    if not can_use_flux2_layernorm_modulate(x, scale, shift, eps=eps, min_rows=_MIN_LN_ROWS):
        return None
    return _launch_flux2_layernorm_modulate(x, scale, shift, eps)


def can_use_flux2_gated_residual_layernorm_modulate(
    x: object,
    update: object,
    gate: object,
    scale: object,
    shift: object,
    *,
    eps: float = 1e-5,
    min_rows: int | None = None,
) -> bool:
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None or not _has_npu_triton_backend():
        return False
    if not isinstance(eps, (int, float)) or isinstance(eps, bool) or eps <= 0:
        return False
    if not (isinstance(x, torch.Tensor) and isinstance(update, torch.Tensor)):
        return False
    if x.ndim != 2 or update.shape != x.shape or update.device != x.device or update.dtype != x.dtype:
        return False
    rows, dim = x.shape
    if dim <= 0 or dim % 16 != 0:
        return False
    if x.device.type != "npu":
        return False
    req_rows = min_rows if min_rows is not None else (_MIN_LN_ROWS if _is_ascend_950(x.device) else _A2_MIN_GRES_ROWS)
    if rows < req_rows:
        return False
    if not (_is_plain_npu_tensor(x, require_contiguous=True) and _is_plain_npu_tensor(update, require_contiguous=True)):
        return False
    if not (_is_valid_1d_mod(gate, dim, x.device, x.dtype) and _is_valid_1d_mod(scale, dim, x.device, x.dtype) and _is_valid_1d_mod(shift, dim, x.device, x.dtype)):
        return False
    block_n = _choose_ln_block_n(dim)
    if _is_stream_capturing(x.device) and _ln_spec_key("gresln", x, dim, block_n, update, gate, scale, shift) not in _WARMED_SPECS:
        return False
    return True


def _launch_flux2_gated_residual_layernorm_modulate(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, dim = x.shape
    block_n = _choose_ln_block_n(dim)
    num_tiles = triton.cdiv(dim, block_n)
    num_vc = _get_num_vectorcore(x.device)
    grid = min(rows, max(1, num_vc * 2), _MAX_GRID)
    res_out = torch.empty_like(x)
    norm_out = torch.empty_like(x)
    dev_idx = _npu_device_index(x.device)
    with torch.npu.device(dev_idx):
        _flux2_gated_res_ln_mod_persistent_kernel[(grid,)](
            x,
            update,
            gate,
            scale,
            shift,
            res_out,
            norm_out,
            rows,
            float(eps),
            DIM=dim,
            BLOCK_N=block_n,
            NUM_TILES=num_tiles,
        )
    if not _is_stream_capturing(x.device):
        _WARMED_SPECS.add(_ln_spec_key("gresln", x, dim, block_n, update, gate, scale, shift))
    return res_out, norm_out


def flux2_gated_residual_layernorm_modulate(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    eps: float = 1e-5,
    min_rows: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not can_use_flux2_gated_residual_layernorm_modulate(x, update, gate, scale, shift, eps=eps, min_rows=min_rows):
        raise ValueError("Unsupported inputs for Ascend NPU FLUX.2 GatedResidual+LayerNorm+Modulate kernel.")
    return _launch_flux2_gated_residual_layernorm_modulate(x, update, gate, scale, shift, eps)


def try_fused_gated_residual_layernorm_modulate(
    norm: object,
    x: object,
    update: object,
    gate: object,
    scale: object,
    shift: object,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not isinstance(x, torch.Tensor):
        return None
    eps = _is_plain_flux2_ln_module(norm, x.dtype)
    if eps is None:
        return None
    if not can_use_flux2_gated_residual_layernorm_modulate(x, update, gate, scale, shift, eps=eps):
        return None
    res_out, norm_out = _launch_flux2_gated_residual_layernorm_modulate(x, update, gate, scale, shift, eps)
    if gate.ndim == 3:
        res_out = res_out.unsqueeze(0)
    return res_out, norm_out
