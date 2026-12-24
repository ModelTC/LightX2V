import math
from itertools import pairwise

import torch

from lightx2v_platform.ops.attn.template import AttnWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

try:
    from ixformer.contrib.vllm_flash_attn import flash_attn_varlen_func
except (ImportError, OSError):
    flash_attn_varlen_func = None


def _make_uniform_cu_seqlens(batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
    if batch_size < 0 or seq_len < 0:
        raise ValueError(f"batch_size and seq_len must be non-negative, got batch_size={batch_size}, seq_len={seq_len}.")
    if batch_size == 0:
        return torch.zeros(2, dtype=torch.int32, device=device)
    return (torch.arange(batch_size + 1, dtype=torch.int32, device=device) * seq_len).contiguous()


def _prepare_cu_seqlens(cu_seqlens, device: torch.device, total_tokens: int, max_seqlen, name: str) -> tuple[torch.Tensor, list[int] | None]:
    if isinstance(cu_seqlens, torch.Tensor):
        tensor = cu_seqlens
    else:
        try:
            tensor = torch.as_tensor(cu_seqlens)
        except Exception as exc:
            raise TypeError(f"{name} must be convertible to a 1D integer tensor.") from exc
    if tensor.dtype == torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise TypeError(f"{name} must have an integer dtype, got {tensor.dtype}.")
    if tensor.ndim != 1 or tensor.numel() < 2:
        raise ValueError(f"{name} must be a 1D tensor with at least two entries, got shape={tuple(tensor.shape)}.")
    # Skip host-device sync on GPU hot paths when max_seqlen is already known.
    values = _validate_cu_seqlens(tensor, total_tokens, name) if (tensor.device.type == "cpu" or max_seqlen is None) else None
    return tensor.to(device=device, dtype=torch.int32).contiguous(), values


def _validate_cu_seqlens(cu_seqlens: torch.Tensor, total_tokens: int, name: str) -> list[int]:
    """Validate cumulative lengths and return them as a small Python list."""
    values = cu_seqlens.detach().to(device="cpu", dtype=torch.int64).tolist()
    if values[0] != 0:
        raise ValueError(f"{name}[0] must be 0, got {values[0]}.")
    for index in range(1, len(values)):
        if values[index] < values[index - 1]:
            raise ValueError(f"{name} must be monotonically non-decreasing, got {values}.")
    if values[-1] != total_tokens:
        raise ValueError(f"{name}[-1] must equal the number of tokens ({total_tokens}), got {values[-1]}.")
    return values


def _as_int(value, name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be a scalar or a single-element tensor, got shape={tuple(value.shape)}.")
        value = value.item()
    elif hasattr(value, "item"):
        value = value.item()
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}.")
    return value


def _resolve_max_seqlen(max_seqlen, seq_values: list[int] | None, name: str) -> int:
    if seq_values is None:
        return _as_int(max_seqlen, name)
    actual_max = max((end - start for start, end in pairwise(seq_values)), default=0)
    if max_seqlen is None:
        return actual_max
    resolved = _as_int(max_seqlen, name)
    if resolved < actual_max:
        raise ValueError(f"{name}={resolved} is smaller than the actual maximum sequence length {actual_max}.")
    return resolved


def _normalize_attention_output(output, total_q: int, query_heads: int, head_dim: int) -> torch.Tensor:
    if not torch.is_tensor(output) or output.ndim not in (2, 3):
        raise RuntimeError(f"ixformer flash_attn_varlen_func returned an invalid attention output: {type(output).__name__}.")
    if output.ndim == 3:
        if output.shape != (total_q, query_heads, head_dim):
            raise RuntimeError(f"Unexpected attention output shape from ixformer: expected {(total_q, query_heads, head_dim)}, got {tuple(output.shape)}.")
        return output.reshape(total_q, query_heads * head_dim)
    if output.shape != (total_q, query_heads * head_dim):
        raise RuntimeError(f"Unexpected attention output shape from ixformer: expected {(total_q, query_heads * head_dim)}, got {tuple(output.shape)}.")
    return output


@PLATFORM_ATTN_WEIGHT_REGISTER("iluvatar_flash_attn")
class IluvatarFlashAttnWeight(AttnWeightTemplate):
    def __init__(self):
        self.config = {}

    def _run_attention(
        self,
        q,
        k,
        v,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        max_seqlen_q=None,
        max_seqlen_kv=None,
        *,
        return_lse=False,
        softmax_scale=None,
        causal=False,
        backend=None,
    ):
        if not all(torch.is_tensor(tensor) for tensor in (q, k, v)):
            raise TypeError("iluvatar_flash_attn expects q, k and v to be torch.Tensor instances.")
        if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
            raise ValueError(f"iluvatar_flash_attn expects Q/K/V to be 3D [tokens, heads, dim] or 4D [batch, seq, heads, dim], got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}.")
        if q.device != k.device or q.device != v.device:
            raise ValueError(f"iluvatar_flash_attn requires Q/K/V on the same device, got q={q.device}, k={k.device}, v={v.device}.")
        if not (q.is_floating_point() and k.is_floating_point() and v.is_floating_point()):
            raise TypeError(f"iluvatar_flash_attn requires floating-point Q/K/V, got q={q.dtype}, k={k.dtype}, v={v.dtype}.")

        is_batched = q.ndim == 4
        batch_size = q.shape[0] if is_batched else None
        seqlen_q = q.shape[1] if is_batched else q.shape[0]
        seqlen_kv = k.shape[1] if is_batched else k.shape[0]

        if is_batched:
            if k.shape[0] != batch_size or v.shape[0] != batch_size:
                raise ValueError(f"iluvatar_flash_attn requires matching batch sizes for Q/K/V, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}.")
            seqlen_kv = k.shape[1]
            if v.shape[1] != seqlen_kv:
                raise ValueError(f"iluvatar_flash_attn requires matching K/V sequence lengths, got k={tuple(k.shape)}, v={tuple(v.shape)}.")
            q = q.reshape(-1, q.shape[-2], q.shape[-1])
            k = k.reshape(-1, k.shape[-2], k.shape[-1])
            v = v.reshape(-1, v.shape[-2], v.shape[-1])

        total_q, total_kv = q.shape[0], k.shape[0]
        if v.shape[0] != total_kv:
            raise ValueError(f"iluvatar_flash_attn requires matching K/V token counts, got k={tuple(k.shape)}, v={tuple(v.shape)}.")

        if is_batched:
            if cu_seqlens_q is None:
                cu_q = _make_uniform_cu_seqlens(batch_size, seqlen_q, q.device)
                values_q = [index * seqlen_q for index in range(batch_size + 1)] if batch_size > 0 else [0, 0]
            else:
                cu_q, values_q = _prepare_cu_seqlens(cu_seqlens_q, q.device, total_q, max_seqlen_q, "cu_seqlens_q")
                if cu_q.numel() < batch_size + 1:
                    raise ValueError(f"4D inputs require at least batch_size + 1 ({batch_size + 1}) entries in cu_seqlens_q, got {cu_q.numel()}.")
            if cu_seqlens_kv is None:
                cu_kv = _make_uniform_cu_seqlens(batch_size, seqlen_kv, k.device)
                values_kv = [index * seqlen_kv for index in range(batch_size + 1)] if batch_size > 0 else [0, 0]
            else:
                cu_kv, values_kv = _prepare_cu_seqlens(cu_seqlens_kv, k.device, total_kv, max_seqlen_kv, "cu_seqlens_kv")
                if cu_kv.numel() < batch_size + 1:
                    raise ValueError(f"4D inputs require at least batch_size + 1 ({batch_size + 1}) entries in cu_seqlens_kv, got {cu_kv.numel()}.")
        else:
            cu_q, values_q = _prepare_cu_seqlens(cu_seqlens_q, q.device, total_q, max_seqlen_q, "cu_seqlens_q") if cu_seqlens_q is not None else (None, None)
            cu_kv, values_kv = _prepare_cu_seqlens(cu_seqlens_kv, k.device, total_kv, max_seqlen_kv, "cu_seqlens_kv") if cu_seqlens_kv is not None else (None, None)

            if cu_q is None and cu_kv is None:
                cu_q = torch.tensor([0, total_q], dtype=torch.int32, device=q.device)
                cu_kv = torch.tensor([0, total_kv], dtype=torch.int32, device=k.device)
                values_q, values_kv = [0, total_q], [0, total_kv]
            elif cu_q is None:
                if total_q == total_kv:
                    cu_q = cu_kv.to(device=q.device, dtype=torch.int32).contiguous()
                    values_q = values_kv
                elif cu_kv.numel() == 2:
                    cu_q = torch.tensor([0, total_q], dtype=torch.int32, device=q.device)
                    values_q = [0, total_q]
                else:
                    raise ValueError("Cannot infer cu_seqlens_q from multi-sequence cu_seqlens_kv when Q and K/V token counts differ.")
            elif cu_kv is None:
                if total_q == total_kv:
                    cu_kv = cu_q.to(device=k.device, dtype=torch.int32).contiguous()
                    values_kv = values_q
                elif cu_q.numel() == 2:
                    cu_kv = torch.tensor([0, total_kv], dtype=torch.int32, device=k.device)
                    values_kv = [0, total_kv]
                else:
                    raise ValueError("Cannot infer cu_seqlens_kv from multi-sequence cu_seqlens_q when Q and K/V token counts differ.")

        if cu_q.numel() != cu_kv.numel():
            raise ValueError(f"cu_seqlens_q and cu_seqlens_kv must have the same number of entries, got {cu_q.numel()} and {cu_kv.numel()}.")

        if q.shape[-1] != k.shape[-1] or q.shape[-1] != v.shape[-1]:
            raise ValueError(f"iluvatar_flash_attn requires matching head_dim, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}.")
        if k.shape[1] != v.shape[1]:
            raise ValueError(f"iluvatar_flash_attn requires matching K/V head counts, got k={tuple(k.shape)}, v={tuple(v.shape)}.")
        if k.shape[1] <= 0 or q.shape[1] % k.shape[1] != 0:
            raise ValueError(f"Query heads ({q.shape[1]}) must be divisible by KV heads ({k.shape[1]}) for Iluvatar flash attention.")

        if q.shape[0] == 0:
            output = q.new_empty((0, q.shape[1] * v.shape[-1]))
            if return_lse:
                return output, torch.empty((0, q.shape[1]), dtype=torch.float32, device=q.device)
            return output

        if flash_attn_varlen_func is None:
            raise ImportError("iluvatar ixformer flash attention is not installed.")

        max_seqlen_q = _resolve_max_seqlen(max_seqlen_q, values_q, "max_seqlen_q")
        max_seqlen_kv = _resolve_max_seqlen(max_seqlen_kv, values_kv, "max_seqlen_kv")

        if q.dtype != v.dtype:
            q = q.to(v.dtype)
        if k.dtype != v.dtype:
            k = k.to(v.dtype)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()

        call_kwargs = {}
        if backend is not None:
            call_kwargs["backend"] = backend
        result = flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_kv,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_kv,
            softmax_scale=softmax_scale,
            causal=causal,
            return_softmax_lse=return_lse,
            **call_kwargs,
        )

        total_q, query_heads = q.shape[0], q.shape[1]
        if not return_lse:
            return _normalize_attention_output(result, total_q, query_heads, v.shape[-1])

        if not isinstance(result, tuple) or len(result) < 2:
            raise RuntimeError("ixformer flash_attn_varlen_func did not return (output, lse) with return_softmax_lse=True.")
        output, lse = result[0], result[1]
        output = _normalize_attention_output(output, total_q, query_heads, v.shape[-1])
        if not torch.is_tensor(lse):
            raise RuntimeError("ixformer flash_attn_varlen_func returned a non-tensor LSE.")
        if lse.ndim == 3 and lse.shape[0] == 1:
            lse = lse.squeeze(0)
        if lse.shape == (query_heads, total_q):
            lse = lse.transpose(0, 1)
        elif lse.shape != (total_q, query_heads):
            raise ValueError(f"Unexpected LSE shape from ixformer: expected {(query_heads, total_q)} or {(total_q, query_heads)}, got {tuple(lse.shape)}.")
        # IxFormer returns LSE in base-2 log space; RingAttn expects natural log.
        lse = (lse.to(dtype=torch.float32) * math.log(2)).contiguous()
        return output, lse

    def apply(self, q, k, v, cu_seqlens_q=None, cu_seqlens_kv=None, max_seqlen_q=None, max_seqlen_kv=None, **kwds):
        return self._run_attention(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            return_lse=False,
            softmax_scale=kwds.get("softmax_scale"),
            causal=bool(kwds.get("causal", False)),
            backend=kwds.get("backend"),
        )

    def apply_with_lse(self, q, k, v, softmax_scale=None, **kwargs):
        """Apply dense attention and return output plus natural-log LSE as [tokens, heads]."""
        return self._run_attention(
            q,
            k,
            v,
            cu_seqlens_q=kwargs.get("cu_seqlens_q"),
            cu_seqlens_kv=kwargs.get("cu_seqlens_kv"),
            max_seqlen_q=kwargs.get("max_seqlen_q"),
            max_seqlen_kv=kwargs.get("max_seqlen_kv"),
            return_lse=True,
            softmax_scale=softmax_scale,
            causal=bool(kwargs.get("causal", False)),
            backend=kwargs.get("backend"),
        )
