import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=("L",))
def compress_kernel(
    X,
    XM,
    L,
    D: tl.constexpr,
    BLOCK_L: tl.constexpr,
    CENTER=None,
    CENTERED: tl.constexpr = False,
):
    idx_l = tl.program_id(0)
    idx_bh = tl.program_id(1)

    offs_l = idx_l * BLOCK_L + tl.arange(0, BLOCK_L)
    offs_d = tl.arange(0, D)

    x_offset = idx_bh * L * D
    xm_offset = idx_bh * ((L + BLOCK_L - 1) // BLOCK_L) * D
    # Triton leaves masked lanes undefined when ``other`` is omitted. The
    # lanes participate in the reduction below, so zero the tail padding.
    x = tl.load(
        X + x_offset + offs_l[:, None] * D + offs_d[None, :],
        mask=offs_l[:, None] < L,
        other=0.0,
    )
    if CENTERED:
        center = tl.load(CENTER + idx_bh * D + offs_d).to(tl.float32)
        # Match the materialized subtraction's rounding before FP32 reduction.
        # Padding must remain zero after centering the partial final block.
        centered = (x.to(tl.float32) - center[None, :]).to(x.dtype)
        x = tl.where(offs_l[:, None] < L, centered, 0.0)

    nx = min(BLOCK_L, L - idx_l * BLOCK_L)
    x_mean = tl.sum(x, axis=0, dtype=tl.float32) / nx
    tl.store(XM + xm_offset + idx_l * D + offs_d, x_mean.to(XM.dtype.element_ty))


def mean_pool(x, BLK, center=None):
    assert x.is_contiguous()

    B, H, L, D = x.shape
    if center is not None:
        assert center.shape == (B, H, 1, D)
        assert center.is_contiguous() and center.dtype == x.dtype and center.device == x.device
    L_BLOCKS = (L + BLK - 1) // BLK
    x_mean = torch.empty((B, H, L_BLOCKS, D), device=x.device, dtype=x.dtype)

    grid = (L_BLOCKS, B * H)
    compress_kernel[grid](x, x_mean, L, D, BLK, center, CENTERED=center is not None)
    return x_mean


def get_block_map(q, k, topk_ratio, BLKQ=64, BLKK=64, fuse_centered_pool=True, center=None):
    if center is None:
        center = torch.mean(k, dim=-2, keepdim=True)  # smooth-k technique in SageAttention
    pooled_qblocks = mean_pool(q, BLKQ)
    pooled_kblocks = mean_pool(k, BLKK, center) if fuse_centered_pool else mean_pool(k - center, BLKK)

    # GQA
    num_q_heads = q.size(1)
    num_kv_heads = k.size(1)
    if num_q_heads != num_kv_heads:
        assert num_q_heads % num_kv_heads == 0, f"Number of Q heads ({num_q_heads}) must be divisible by number of KV heads ({num_kv_heads})"
        repeat_factor = num_q_heads // num_kv_heads
        pooled_kblocks = pooled_kblocks.repeat_interleave(repeat_factor, dim=1)

    pooled_score = pooled_qblocks @ pooled_kblocks.transpose(-1, -2)

    K = pooled_score.shape[-1]
    # Match the training router: short sequences still retain one key block.
    topk = max(1, min(K, int(topk_ratio * K)))
    lut = torch.topk(pooled_score, topk, dim=-1, sorted=False).indices

    sparse_map = torch.zeros_like(pooled_score, dtype=torch.int8)
    sparse_map.scatter_(-1, lut, 1)
    return sparse_map, lut, topk


def get_cuda_arch(device_index=None):
    """Return the CUDA compute capability as ``sm<major><minor>``.

    Returns ``None`` when CUDA is unavailable (e.g. on Intel XPU or CPU), so
    callers that branch on the architecture take their generic path.
    """
    if not torch.cuda.is_available():
        return None
    if device_index is None:
        device_index = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(device_index)
    return f"sm{major}{minor}"


def sla_num_stages(device, default: int, xpu_cap: int = 2) -> int:
    """Clamp software-pipelining stages for backends with a smaller register file.

    The 3-5 stage pipelines tuned for Ampere/Hopper can spill registers on
    Intel Xe, so keep XPU launches at ``xpu_cap`` or fewer stages.
    """
    if torch.device(device).type == "xpu":
        return min(default, xpu_cap)
    return default
