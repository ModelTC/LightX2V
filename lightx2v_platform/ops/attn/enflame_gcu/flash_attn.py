import math

import torch
from loguru import logger

from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.ops.attn.template import AttnWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

FLASH_ATTN_3_AVAILABLE = False
FLASH_ATTN_2_AVAILABLE = False
flash_attn_interface = None
flash_attn_varlen_func = None

try:
    import flash_attn_interface

    flash_attn_interface.flash_attn_varlen_func  # Test if function exists
    FLASH_ATTN_3_AVAILABLE = True
    logger.info("Flash Attention 3 is available for Enflame GCU")
except (ImportError, AttributeError):
    try:
        from flash_attn import flash_attn_varlen_func

        FLASH_ATTN_2_AVAILABLE = True
        logger.info("Flash Attention 2 is available for Enflame GCU")
    except ImportError:
        logger.warning("Flash Attention not found. Will use PyTorch SDPA as fallback.")


def _prepare_cu_seqlens(offsets, tokens, max_seqlen, device):
    if offsets is not None:
        return offsets.to(device=device, dtype=torch.int32)
    if max_seqlen is None or max_seqlen <= 0 or tokens % max_seqlen:
        raise ValueError("Implicit sequence lengths require a uniform batch.")
    return torch.arange(0, tokens + 1, max_seqlen, dtype=torch.int32, device=device)


@PLATFORM_ATTN_WEIGHT_REGISTER("flash_attn_enflame_gcu")
class FlashAttnEnflameGcu(AttnWeightTemplate):
    """Enflame GCU attention with FA3, FA2 and PyTorch SDPA in preference order."""

    use_flash_attn = FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE
    cu_seqlens_on_device = use_flash_attn

    def __init__(self, weight_name="flash_attn_enflame_gcu"):
        super().__init__(weight_name)
        self.use_flash_attn_3 = FLASH_ATTN_3_AVAILABLE

    def apply(
        self,
        q,
        k,
        v,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        max_seqlen_q=None,
        max_seqlen_kv=None,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        deterministic=False,
        **kwargs,
    ):
        """Apply attention and return [query_tokens, channels].

        FlashAttention supports packed sequences via offsets or uniform lengths.
        For batched SDPA, pass explicit offsets for packed 3D inputs or use
        [batch, tokens, heads, head_dim] inputs.
        """
        if not self.use_flash_attn:
            if q.ndim == 3 and any(cu is not None and cu.numel() > 2 for cu in (cu_seqlens_q, cu_seqlens_kv)):
                from lightx2v.common.ops.attn.torch_sdpa_varlen import TorchSDPAVarlenWeight

                cu_q = _prepare_cu_seqlens(cu_seqlens_q, q.shape[0], max_seqlen_q, "cpu")
                cu_kv = cu_q if cu_seqlens_q is cu_seqlens_kv else _prepare_cu_seqlens(cu_seqlens_kv, k.shape[0], max_seqlen_kv, "cpu")
                return TorchSDPAVarlenWeight().apply(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_kv=cu_kv, causal=causal, drop_rate=dropout_p)

            return self._sdpa_fallback(q, k, v, causal, dropout_p)

        out_dtype = q.dtype
        dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        device = q.device if q.device.type == "gcu" or not AI_DEVICE else AI_DEVICE
        q = q.to(device=device, dtype=dtype)
        k = k.to(device=q.device, dtype=dtype)
        v = v.to(device=q.device, dtype=dtype)

        if max_seqlen_q is not None:
            max_seqlen_q = int(max_seqlen_q)
        if max_seqlen_kv is not None:
            max_seqlen_kv = int(max_seqlen_kv)

        # Ulysses provides lengths only. Explicit offsets are shared by identity.
        shared = cu_seqlens_q is cu_seqlens_kv
        if shared and cu_seqlens_q is None:
            shared = q.shape[0] == k.shape[0] and max_seqlen_q == max_seqlen_kv
        cu_seqlens_q = _prepare_cu_seqlens(cu_seqlens_q, q.shape[0], max_seqlen_q, q.device)
        cu_seqlens_kv = cu_seqlens_q if shared else _prepare_cu_seqlens(cu_seqlens_kv, k.shape[0], max_seqlen_kv, q.device)

        if self.use_flash_attn_3:
            attention = flash_attn_interface.flash_attn_varlen_func
            options = {"seqused_q": None, "seqused_k": None}
        else:
            attention = flash_attn_varlen_func
            options = {"dropout_p": dropout_p, "window_size": window_size}

        output = attention(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_kv,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_kv,
            softmax_scale=softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(q.shape[-1]),
            causal=causal,
            deterministic=deterministic,
            **options,
        )
        if isinstance(output, (tuple, list)):
            output = output[0]
        return output.flatten(1).to(out_dtype)

    def _sdpa_fallback(self, q, k, v, causal, dropout_p):
        if q.ndim == 3:
            q, k, v = (x.unsqueeze(0) for x in (q, k, v))

        out = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal, dropout_p=dropout_p)
        return out.transpose(1, 2).reshape(-1, out.shape[1] * out.shape[-1])
