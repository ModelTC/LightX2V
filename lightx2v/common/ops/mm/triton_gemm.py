"""Descriptor-based Triton BF16/FP16 GEMM ported from Inductor's Xe2 template.

The kernel mirrors PyTorch Inductor's persistent TMA matmul template for Xe2
(``triton_xpu_persistent_tma_mm``): rank-2 tensor descriptors perform 2D block
IO for the A/W tiles and the output tile, and a persistent grid walks the
output tiles in L2-friendly GROUP_M order. On Xe2 the 2D block IO surface needs
16-byte aligned inner extents and row pitches, so ``triton_linear`` requires K
(and N) to be aligned to 16 bytes (8 BF16/FP16 elements) and returns ``None``
otherwise for the caller to fall back.

``triton_linear`` accepts the standard ``F.linear`` layout (input ``[M, K]``,
weight ``[N, K]``, optional bias ``[N]``) and returns ``None`` whenever the
descriptor kernel cannot be used, so callers can fall back to their default
implementation.
"""

from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
    HAS_TENSOR_DESCRIPTOR_API = hasattr(tl, "make_tensor_descriptor")
except ImportError:  # pragma: no cover - Triton is optional in some setups
    triton = None
    tl = None
    HAS_TRITON = False
    HAS_TENSOR_DESCRIPTOR_API = False


@dataclass(frozen=True)
class GemmLaunchConfig:
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    group_m: int


def _device_type(device):
    if hasattr(device, "type"):
        return device.type
    if isinstance(device, str):
        return torch.device(device).type
    return str(device)


def _sm_count(device):
    if _device_type(device) == "xpu":
        try:
            return int(torch.xpu.get_device_properties(device).multi_processor_count)
        except Exception:
            return 32
    if _device_type(device) == "cuda":
        try:
            return int(torch.cuda.get_device_properties(device).multi_processor_count)
        except Exception:
            return 108
    return 32


def triton_gemm_launch_config(device, *, m, n, k, elem_size=2):
    """Tile/warp/stage heuristic for the persistent descriptor GEMM.

    Values are selected from measurements on Intel Arc Pro B70 (32 Xe-cores).
    Wide-N shapes (28672-like) prefer 128x512 tiles with 32 warps and 32-wide K
    tiles so the output tile stays resident; narrower shapes use 128x256 tiles
    with 16 warps; small-M shapes shrink to 128x128 to keep enough tiles busy.
    """
    if _device_type(device) == "xpu":
        if m <= 256:
            return GemmLaunchConfig(128, 128, 64, 16, 2, 8)
        if n >= 16384:
            return GemmLaunchConfig(128, 512, 32, 32, 2, 8)
        return GemmLaunchConfig(128, 256, 32, 16, 2, 8)
    return GemmLaunchConfig(128, 128, 64, 8, 3, 8)


if HAS_TRITON:

    @triton.jit
    def _persistent_gemm_desc_kernel(
        A,
        W,
        BIAS,
        OUT,
        M,
        N,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        NUM_SMS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        start_pid = tl.program_id(0).to(tl.int64)
        grid_m = tl.cdiv(M, BLOCK_M)
        grid_n = tl.cdiv(N, BLOCK_N)
        num_tiles = grid_m * grid_n
        width = GROUP_M * grid_n

        a_desc = tl.make_tensor_descriptor(
            A, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K]
        )
        w_desc = tl.make_tensor_descriptor(
            W, shape=[N, K], strides=[K, 1], block_shape=[BLOCK_N, BLOCK_K]
        )
        o_desc = tl.make_tensor_descriptor(
            OUT, shape=[M, N], strides=[N, 1], block_shape=[BLOCK_M, BLOCK_N]
        )

        loop_step = min(NUM_SMS, num_tiles)
        for tile_id in tl.range(start_pid, num_tiles, loop_step):
            group_id = tile_id // width
            group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
            pid_m = group_id * GROUP_M + (tile_id % group_size)
            pid_n = (tile_id % width) // group_size

            rm = (pid_m * BLOCK_M).to(tl.int32)
            rn = (pid_n * BLOCK_N).to(tl.int32)
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

            # ``k_idx * BLOCK_K`` proves the aligned K offset that Xe2 2D
            # block loads need for the A/W descriptors.
            for k_idx in tl.range(0, tl.cdiv(K, BLOCK_K)):
                rk = (k_idx * BLOCK_K).to(tl.int32)
                a = tl.load_tensor_descriptor(a_desc, [rm, rk])
                w = tl.load_tensor_descriptor(w_desc, [rn, rk])
                acc = tl.dot(a, tl.trans(w), acc)

            if HAS_BIAS:
                bias = tl.load(
                    BIAS + pid_n * BLOCK_N + tl.arange(0, BLOCK_N),
                    mask=pid_n * BLOCK_N + tl.arange(0, BLOCK_N) < N,
                    other=0.0,
                ).to(tl.float32)
                acc = acc + bias[None, :]

            tl.store_tensor_descriptor(o_desc, [rm, rn], acc.to(OUT.type.element_ty))


def _aligned(ptr, alignment=16):
    return ptr % alignment == 0


def triton_linear(x: torch.Tensor, weight: torch.Tensor, bias=None):
    """``F.linear`` using the descriptor GEMM; ``None`` when unsupported."""
    if not (HAS_TRITON and HAS_TENSOR_DESCRIPTOR_API):
        return None
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        return None
    if _device_type(x.device) not in ("xpu", "cuda"):
        return None
    if x.device != weight.device or x.dtype != weight.dtype:
        return None
    if x.dtype not in (torch.bfloat16, torch.float16):
        return None
    if x.ndim != 2 or weight.ndim != 2:
        return None
    if not x.is_contiguous():
        return None
    m, k = x.shape
    # MM weight storage keeps the checkpoint [N, K] matrix as a [K, N] view
    # with unit column stride; normalize both orientations to contiguous [N, K].
    if weight.shape[1] == k and weight.stride() == (k, 1):
        n = weight.shape[0]
    elif weight.shape[0] == k and weight.stride() == (1, k):
        weight = weight.transpose(0, 1)
        n = weight.shape[0]
    else:
        return None
    if m == 0 or n == 0 or k < 16:
        return None
    elem_size = x.element_size()
    # Xe2 2D block IO requires 16-byte aligned inner extents and row pitches.
    if (n * elem_size) % 16 != 0:
        return None
    if (k * elem_size) % 16 != 0:
        return None
    if not _aligned(x.data_ptr()) or not _aligned(weight.data_ptr()):
        return None
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.ndim != 1 or bias.shape[0] != n:
            return None
        if bias.device != x.device or not bias.is_contiguous():
            return None

    cfg = triton_gemm_launch_config(x.device, m=m, n=n, k=k, elem_size=elem_size)
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if not _aligned(out.data_ptr()):
        return None
    num_tiles = triton.cdiv(m, cfg.block_m) * triton.cdiv(n, cfg.block_n)
    num_sms = min(_sm_count(x.device), num_tiles)
    grid = (num_sms,)
    _persistent_gemm_desc_kernel[grid](
        x,
        weight,
        bias,
        out,
        m,
        n,
        k,
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k,
        GROUP_M=cfg.group_m,
        NUM_SMS=num_sms,
        HAS_BIAS=bias is not None,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )
    return out
