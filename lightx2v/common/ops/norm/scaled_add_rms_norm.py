import torch
import triton
import triton.language as tl


@triton.jit
def _scaled_add_rms_norm(x, branch, scale, weight, out, normed, eps: tl.constexpr, WIDTH: tl.constexpr):
    cols = tl.arange(0, WIDTH)
    offsets = tl.program_id(0).to(tl.int64) * WIDTH + cols
    value = tl.load(x + offsets)
    update = tl.load(branch + offsets).to(tl.float32)
    factor = tl.load(scale + cols).to(tl.float32)
    residual = value + update * factor
    tl.store(out + offsets, residual)

    inv_rms = tl.rsqrt(tl.sum(residual * residual, axis=0) / WIDTH + eps)
    tl.store(normed + offsets, residual * inv_rms * tl.load(weight + cols))


def scaled_add_rms_norm(x, branch, scale, norm):
    """Return the updated FP32 residual and its RMSNorm in the branch dtype."""
    width = x.shape[-1]
    weight = norm.weight
    if width.bit_count() != 1 or width * x.element_size() > 65536:
        raise ValueError("Scaled residual RMSNorm requires a power-of-two width and at most 64 KiB per residual row")
    if x.shape != branch.shape or scale.shape != (width,) or weight.shape != (width,):
        raise ValueError("Expected matching residual and branch shapes and one scale and weight per channel")
    if not all(t.is_contiguous() for t in (x, branch, scale, weight)):
        raise ValueError("Scaled residual RMSNorm requires contiguous inputs")
    out = torch.empty_like(x)
    normed = torch.empty_like(branch)
    with torch.cuda.device(x.device):
        _scaled_add_rms_norm[(x.numel() // width,)](x, branch, scale, weight, out, normed, norm.eps, width, num_warps=8)
    return out, normed
