"""AMD ROCm attention using AITER."""

import torch

from lightx2v_platform.base.amd_rocm import AITER_INSTALL_CMD, IS_AMD_ROCM, is_rdna4
from lightx2v_platform.ops.attn.template import AttnWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

# The gfx11/gfx12 CK FMHA forward runs one head's Q tiles together only for bhsd q (sequence stride == head dim).
# With bshd input the workgroups running at once read the K/V of every head, which misses the caches once that K/V
# outgrows the last-level cache (64 MB on gfx1201).
_HEAD_MAJOR_MIN_KV_BYTES = 64 << 20


def _head_major_view(t):
    """Store each head contiguously while keeping AITER's logical [S, H, D] shape."""
    return t.transpose(0, 1).contiguous().transpose(0, 1)


@torch.compiler.disable
def _to_bhsd(q, k, v):
    """Keep the changing memory budget out of the compiled graph."""
    free, _ = torch.cuda.mem_get_info(q.device)
    free += torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device)
    # CK outputs FP16 or BF16, including BF16 for FP8 inputs.
    free -= q.shape[0] * q.shape[1] * v.shape[-1] * 2

    if free >= q.nbytes + k.nbytes + v.nbytes:
        return _head_major_view(q), _head_major_view(k), _head_major_view(v)
    if free >= q.nbytes:
        return _head_major_view(q), k, v
    return q, k, v


@PLATFORM_ATTN_WEIGHT_REGISTER("aiter_attn")
class AiterAttnWeight(AttnWeightTemplate):
    """Run dense or packed attention and return [query_tokens, channels]."""

    cu_seqlens_on_device = True

    def __init__(self):
        self.config = {}
        if not IS_AMD_ROCM:
            raise RuntimeError("aiter_attn requires AMD ROCm (torch.version.hip is not set).")

        try:
            from aiter import core, flash_attn_func, flash_attn_varlen_func
        except ImportError as exc:
            raise ImportError(f"aiter_attn requires AITER. Install it with:\n{AITER_INSTALL_CMD}") from exc

        # The AITER revision in the MI350 image predates the CK switch.
        self.use_ck = getattr(core, "ENABLE_CK", False)
        self.flash_attn_func = flash_attn_func
        self.flash_attn_varlen_func = flash_attn_varlen_func

    def apply(
        self,
        q,
        k,
        v,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        max_seqlen_q=None,
        max_seqlen_kv=None,
        **kwargs,
    ):
        if q.ndim == 4:
            # AITER v0.1.21 generates the dense CK kernels for gfx9 only. On RDNA4 the dense call fails with
            # "invalid argument for fmha_fwd", so a uniform batch goes through the varlen kernels there.
            if cu_seqlens_q is None and cu_seqlens_kv is None and not is_rdna4(q.device):
                return self.flash_attn_func(q, k, v).reshape(q.shape[0] * q.shape[1], -1)

            # A side without cu_seqlens has uniform sequence lengths.
            if cu_seqlens_q is None:
                max_seqlen_q = q.shape[1]
                cu_seqlens_q = torch.arange(0, (q.shape[0] + 1) * max_seqlen_q, max_seqlen_q, dtype=torch.int32, device=q.device)
            if cu_seqlens_kv is None:
                max_seqlen_kv = k.shape[1]
                cu_seqlens_kv = torch.arange(0, (k.shape[0] + 1) * max_seqlen_kv, max_seqlen_kv, dtype=torch.int32, device=k.device)
            q, k, v = q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1)

        if cu_seqlens_q is not None and cu_seqlens_q.is_cpu:
            cu_seqlens_q = cu_seqlens_q.to(q.device, non_blocking=True)
        if cu_seqlens_kv is not None and cu_seqlens_kv.is_cpu:
            cu_seqlens_kv = cu_seqlens_kv.to(k.device, non_blocking=True)

        single_sequence = cu_seqlens_q is not None and cu_seqlens_q.numel() == 2
        if self.use_ck and single_sequence and k.nbytes + v.nbytes > _HEAD_MAJOR_MIN_KV_BYTES and is_rdna4(q.device):
            q, k, v = _to_bhsd(q, k, v)

        output = self.flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv)
        return output.flatten(1)
