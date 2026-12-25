"""RMS normalization along the final dimension of inference activations."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm(X, W, Y, rows, stride, eps, WIDTH: tl.constexpr, COLS: tl.constexpr, ROWS: tl.constexpr):
    # Multiple short rows per program amortize weight loads for per-head norms.
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    valid = (row[:, None] < rows) & (col[None, :] < WIDTH)
    x = tl.load(X + row[:, None] * stride + col[None, :], mask=valid, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / WIDTH + eps)
    y = x * inv[:, None]
    if W is not None:
        weight = tl.load(W + col, mask=col < WIDTH, other=0.0).to(tl.float32)
        y *= weight[None, :]
    tl.store(Y + row[:, None] * WIDTH + col[None, :], y, mask=valid)


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    """Return a contiguous tensor, preserving the input dtype and leading dimensions."""
    width = x.shape[-1]
    if weight is not None:
        if weight.numel() != width or weight.device != x.device:
            raise ValueError("RMSNorm weight must have one value per column on the input device")
        weight = weight.contiguous()
    if x.numel() == 0:
        return torch.empty_like(x, memory_format=torch.contiguous_format)
    if width > 65536:
        # Keep unusual wide rows within the per-program register budget.
        values = x.float()
        norm = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
        return (norm if weight is None else norm * weight.view(-1)).to(x.dtype)
    data = x.reshape(-1, width)
    if data.stride(-1) != 1:
        data = data.contiguous()
    rows = data.shape[0]
    cols = triton.next_power_of_2(width)
    group = min(32, max(1, 2048 // cols))
    num_warps = 8 if cols >= 4096 else 4
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        _rms_norm[(triton.cdiv(rows, group),)](data, weight, out, rows, data.stride(0), eps, width, cols, group, num_warps=num_warps)
    return out
