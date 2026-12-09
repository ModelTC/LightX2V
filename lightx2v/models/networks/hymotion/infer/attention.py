from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER

_attention = None


def attention(q, k, v, attn_mask=None, causal=False):
    global _attention
    if _attention is None:
        _attention = ATTN_WEIGHT_REGISTER["torch_sdpa"]()
    b, s, h, d = q.shape
    return _attention.apply(q, k, v, attn_mask=attn_mask, causal=causal).reshape(b, s, h * d)


class Attention:
    """Accept BHSD, preserve B=1, pass masks instead of silently dropping them."""

    def __init__(self):
        self.op = ATTN_WEIGHT_REGISTER["torch_sdpa"]()

    def __call__(self, q, k, v, mask=None, causal=False, scale=None):
        # Existing SDPA uses the standard scale. Preserve explicit CLIP scales.
        if scale is not None:
            q = q * (scale * q.shape[-1] ** 0.5)
        b, h, n, d = q.shape
        y = self.op.apply(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, causal=causal)
        return y.reshape(b, n, h, d).transpose(1, 2)
