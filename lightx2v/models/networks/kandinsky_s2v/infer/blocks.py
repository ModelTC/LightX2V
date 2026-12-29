import torch

from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight
from lightx2v.models.networks.kandinsky_s2v.infer.utils import apply_rotary, gelu, rms_norm


@torch.library.custom_op("lightx2v::kandinsky_s2v_sdpa", mutates_args=())
def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    # Let the runtime choose the SDPA kernel with the same backend settings as eager.
    return TorchSDPAWeight().apply(q=q, k=k, v=v, attn_mask=mask)


@_sdpa.register_fake
def _sdpa_output(q, k, v, mask):
    out = q.new_empty((*q.shape[:-2], q.shape[-2] * v.shape[-1]))
    return out.squeeze(0) if q.ndim == 4 else out


def sdpa(calculator, q, k, v, mask=None):
    if torch.compiler.is_compiling():
        return _sdpa(q, k, v, mask)
    return calculator.apply(q=q, k=k, v=v, attn_mask=mask, max_seqlen_q=q.shape[-3], max_seqlen_kv=k.shape[-3])


def project_qkv(weights, hidden_states, num_heads, cond=None, rope=None):
    cond = hidden_states if cond is None else cond
    query = weights.to_query.apply(hidden_states).unflatten(-1, (num_heads, -1))
    key = weights.to_key.apply(cond).unflatten(-1, (num_heads, -1))
    value = weights.to_value.apply(cond).unflatten(-1, (num_heads, -1))
    query = rms_norm(query, weights.query_norm.tensor)
    key = rms_norm(key, weights.key_norm.tensor)
    if rope is not None:
        query = apply_rotary(query, rope)
        key = apply_rotary(key, rope)
    return query, key, value


def attention(weights, hidden_states, num_heads, cond=None, rope=None):
    query, key, value = project_qkv(weights, hidden_states, num_heads, cond, rope)
    out = sdpa(weights.calculate, query, key, value)
    return weights.out_layer.apply(out)


def feed_forward(weights, hidden_states):
    return weights.out_layer.apply(gelu(weights.in_layer.apply(hidden_states)))
