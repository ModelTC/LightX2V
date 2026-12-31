"""gfx1201 SageAttention from AITER: INT8 QK^T, FP8 PV, FP32 accumulation.

Needs an AITER build that exports ``aiter.gfx1201_sage_attention`` (ROCm/aiter#6390).
The kernel covers non-causal self-attention on gfx1201 with BF16 [B, S, H, 128] Q/K/V
and one sequence per batch row. Other calls run on ``aiter_attn``.
Select with ``attn_type=gfx1201_sage_attn``. Lossy like SageAttention: Q/K are
quantized per 32-row block and V per channel.
"""

import torch

from lightx2v_platform.base.amd_rocm import AITER_INSTALL_CMD
from lightx2v_platform.ops.attn.amd_rocm.flash_attn import AiterAttnWeight
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

_HEAD_DIM = 128
_BLOCK_ROWS = 32


@PLATFORM_ATTN_WEIGHT_REGISTER("gfx1201_sage_attn")
class Gfx1201SageAttnWeight(AiterAttnWeight):
    def __init__(self):
        super().__init__()
        try:
            from aiter import gfx1201_sage_attention
        except ImportError as exc:
            raise ImportError(f"gfx1201_sage_attn requires an AITER build with gfx1201_sage_attention (ROCm/aiter#6390). Install AITER with:\n{AITER_INSTALL_CMD}") from exc
        self.sage_attention = gfx1201_sage_attention
        self._gfx1201 = {}

    def _is_gfx1201(self, device):
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index not in self._gfx1201:
            self._gfx1201[index] = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0] == "gfx1201"
        return self._gfx1201[index]

    def _dense_bshd(self, q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv):
        """Return q, k, v as [B, S, H, D] if one kernel call covers them, else None."""
        if q.ndim == 4:
            if cu_seqlens_q is not None or cu_seqlens_kv is not None:
                return None
        elif q.ndim == 3:
            # A packed batch qualifies only when it holds a single sequence.
            for cu, max_len in ((cu_seqlens_q, max_seqlen_q), (cu_seqlens_kv, max_seqlen_kv)):
                if cu is not None and cu.numel() != 2:
                    return None
                if max_len is not None and max_len != q.shape[0]:
                    return None
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        else:
            return None
        batch, seq, heads, dim = q.shape
        if (
            q.shape != k.shape
            or k.shape != v.shape
            or dim != _HEAD_DIM
            or min(batch, seq, heads) == 0
            or any(t.dtype != torch.bfloat16 or t.device != q.device or t.requires_grad for t in (q, k, v))
            or batch * -(-seq // _BLOCK_ROWS) * _BLOCK_ROWS * heads * dim > 2**31 - 1
            or not self._is_gfx1201(q.device)
        ):
            return None
        return q.contiguous(), k.contiguous(), v.contiguous()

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
        dense = None
        if not kwargs.get("causal", False) and kwargs.get("attn_mask") is None:
            dense = self._dense_bshd(q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv)
        if dense is None:
            return super().apply(q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv, **kwargs)
        out = self.sage_attention(*dense)
        return out.reshape(out.shape[0] * out.shape[1], -1)
