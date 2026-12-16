"""AMD ROCm attention using AITER."""

import torch

from lightx2v_platform.base.amd_rocm import AITER_INSTALL_CMD, IS_AMD_ROCM
from lightx2v_platform.ops.attn.template import AttnWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER


@PLATFORM_ATTN_WEIGHT_REGISTER("aiter_attn")
class AiterAttnWeight(AttnWeightTemplate):
    """Run dense or packed attention and return [query_tokens, channels]."""

    def __init__(self):
        self.config = {}
        if not IS_AMD_ROCM:
            raise RuntimeError("aiter_attn requires AMD ROCm (torch.version.hip is not set).")

        try:
            from aiter import flash_attn_func, flash_attn_varlen_func
        except ImportError as exc:
            raise ImportError(f"aiter_attn requires AITER. Install it with:\n{AITER_INSTALL_CMD}") from exc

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
            if cu_seqlens_q is None and cu_seqlens_kv is None:
                return self.flash_attn_func(q, k, v).reshape(q.shape[0] * q.shape[1], -1)

            # If only one side is packed, the other has uniform sequence lengths.
            if cu_seqlens_q is None:
                max_seqlen_q = q.shape[1]
                cu_seqlens_q = torch.arange(0, (q.shape[0] + 1) * max_seqlen_q, max_seqlen_q, dtype=torch.int32, device=q.device)
            elif cu_seqlens_kv is None:
                max_seqlen_kv = k.shape[1]
                cu_seqlens_kv = torch.arange(0, (k.shape[0] + 1) * max_seqlen_kv, max_seqlen_kv, dtype=torch.int32, device=k.device)
            q, k, v = q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1)

        if cu_seqlens_q is not None and cu_seqlens_q.is_cpu:
            cu_seqlens_q = cu_seqlens_q.to(q.device, non_blocking=True)
        if cu_seqlens_kv is not None and cu_seqlens_kv.is_cpu:
            cu_seqlens_kv = cu_seqlens_kv.to(k.device, non_blocking=True)

        output = self.flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv)
        return output.flatten(1)
