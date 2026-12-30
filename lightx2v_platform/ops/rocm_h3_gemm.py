# SPDX-License-Identifier: Apache-2.0
"""Single-device gfx1151 WMMA projections for MiniMax-H3 inference."""

from functools import lru_cache
from pathlib import Path

import torch

# (mode, input width, logical output width)
_SHAPES = {
    torch.float16: {(1, 2048, 8192), (2, 8192, 2048), (2, 2048, 6144), (2, 2048, 2048)},
    torch.bfloat16: {(1, 5376, 14336), (2, 14336, 5376), (2, 5376, 7168), (2, 7168, 5376)},
}


def tile(x, pair=False):
    """Pack 128x16 panels. Paired panels interleave 64 value and 64 gate rows."""
    if x.ndim != 2 or x.dtype not in _SHAPES or not x.numel() or x.shape[1] % 16:
        raise ValueError("Expected a nonempty FP16 or BF16 matrix with width divisible by 16")
    m, k = x.shape
    if pair:
        if m % 128:
            raise ValueError("Paired weights require a multiple of 128 rows")
        return x.reshape(2, m // 128, 64, k // 16, 16).permute(1, 3, 0, 2, 4).contiguous().view(m, k)
    if m % 128:
        x = torch.nn.functional.pad(x, (0, 0, 0, -m % 128))
    return x.reshape(-1, 128, k // 16, 16).transpose(1, 2).contiguous().view(-1, k)


@lru_cache(None)
def _kernel(device, k, n, half, swiglu, group, gate):
    if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1151":
        raise RuntimeError("MiniMax-H3 WMMA requires gfx1151")
    source = Path(__file__).with_suffix(".hip").read_text(encoding="utf-8")
    options = {"K": k, "N": n, "HALF": half, "SWIGLU": swiglu, "GROUP": group, "GATE": gate}
    defines = "".join(f"#define H3_{key} {int(value)}\n" for key, value in options.items())
    return torch.cuda._compile_kernel(defines + source, "h3_gemm", nvcc_options=["-O3", "-ffp-contract=off"])


def run(x, w, m, mode, bias=None, group=8, out=None, residual=None):
    """Multiply two tiled matrices. Mode 1 returns packed SwiGLU, mode 2 returns a row-major projection."""
    if not torch.version.hip or not x.is_cuda or x.ndim != 2 or w.ndim != 2 or x.dtype not in _SHAPES:
        raise ValueError("Expected ROCm FP16 or BF16 matrices")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (m, mode, group)) or not 0 < m <= 120000 or not 1 <= group <= 128:
        raise ValueError("Invalid WMMA row count or group size")
    padded, k = x.shape
    n = w.shape[0] // 2 if mode == 1 else w.shape[0]
    if (mode, k, n) not in _SHAPES[x.dtype] or w.shape != (n * (2 if mode == 1 else 1), k) or padded != (m + 127) // 128 * 128:
        raise ValueError("Unsupported H3 projection or invalid panel dimensions")

    def check(t, shape, dtype=x.dtype, alignment=16, stride=None):
        if t is None or t.device != x.device or t.shape != shape or t.dtype != dtype or t.data_ptr() % alignment:
            raise ValueError("Invalid H3 tensor device, dimensions, dtype or alignment")
        if not (t.is_contiguous() if stride is None else t.stride() == stride):
            raise ValueError("Invalid H3 tensor strides")

    check(x, x.shape)
    check(w, w.shape)
    half = x.dtype == torch.float16
    if half:
        check(bias, (w.shape[0],))
    elif bias is not None:
        raise ValueError("DiT projections must be bias-free")
    args = [x, w, out, bias if half else w, m]
    if residual is not None:
        if half or mode != 2 or n != 5376:
            raise ValueError("Residual modulation requires a DiT output projection")
        r, gate, indices = residual
        check(r, (m, n))
        if gate.ndim != 2 or not 0 < gate.shape[0] <= (2**31 - 1) // (6 * n):
            raise ValueError("Invalid modulation table size")
        check(gate, (gate.shape[0], n), stride=(6 * n, 1))
        check(indices, (m,), torch.int32, 4)
        args.extend((r, gate, indices, gate.shape[0]))

    shape = (padded if mode == 1 else m, n)
    if out is not None:
        check(out, shape)
        inputs = (x, w, bias) if half else (x, w, *(residual or ()))
        if any(t.untyped_storage().data_ptr() == out.untyped_storage().data_ptr() for t in inputs):
            raise ValueError("Output must not alias any input")
    with torch.cuda.device(x.device):
        if residual is not None:
            torch._assert_async(((indices >= 0) & (indices < gate.shape[0])).all(), "Invalid H3 modulation index")
        kernel = _kernel(x.device, k, n, half, mode == 1, group, residual is not None)
        args[2] = x.new_empty(shape) if out is None else out
        blocks = (padded // 128) * (w.shape[0] // 128)
        # _compile_kernel launches on the current stream of the guarded device.
        kernel(grid=(blocks, 1, 1), block=(128, 1, 1), args=args)
        return args[2]
