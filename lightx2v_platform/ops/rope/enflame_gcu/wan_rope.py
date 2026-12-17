from threading import local

import torch

from lightx2v_platform.ops.rope.rope_template import RopeTemplate
from lightx2v_platform.registry_factory import PLATFORM_ROPE_REGISTER

# Wan constructs one RoPE object per block. Keep one slot per thread across blocks.
_scratch = local()


@PLATFORM_ROPE_REGISTER("gcu_wan_rope")
class GcuWanRope(RopeTemplate):
    def __init__(self, layout="interleaved", compute_dtype=torch.float32):
        super().__init__(layout=layout, compute_dtype=compute_dtype)
        if layout != "interleaved":
            raise ValueError("GcuWanRope only supports interleaved layout.")

    def _scratch_key(self, device):
        if torch.is_grad_enabled() or torch._dynamo.is_compiling():
            return None
        if device.type == "cpu":
            return device, None, torch.is_inference_mode_enabled()
        if device.type != "gcu":
            return None

        backend = getattr(torch, "gcu", None)
        current_stream = getattr(backend, "current_stream", None)
        if current_stream is None:
            return None
        is_capturing = getattr(backend, "is_current_stream_capturing", None)
        with backend.device(device):
            if is_capturing is not None and is_capturing():
                return None
            stream = current_stream()
        return device, stream, torch.is_inference_mode_enabled()

    def _as_float32(self, x, scratch_key):
        if scratch_key is None or x.dtype == torch.float32:
            return x.to(torch.float32)
        key = (*scratch_key, x.shape)
        cached_key, scratch = getattr(_scratch, "entry", (None, None))
        if cached_key != key:
            scratch = torch.empty(x.shape, dtype=torch.float32, device=x.device)
            _scratch.entry = key, scratch
        return scratch.copy_(x)

    def _rotate(self, x, seq_len, heads, cos, sin, scratch_key):
        pairs = self._as_float32(x[:seq_len], scratch_key).reshape(seq_len, heads, -1, 2)
        real, imag = pairs[..., 0], pairs[..., 1]
        return torch.stack([real * cos - imag * sin, real * sin + imag * cos], dim=-1).flatten(2)

    def apply(self, xq: torch.Tensor, xk: torch.Tensor, cos_sin_cache: torch.Tensor):
        """
        Apply WAN RoPE using PyTorch operations, optimized for GCU.

        This implementation converts tensors to float32 for computation
        to avoid dtype mismatch issues on GCU hardware.

        Args:
            xq: Query tensor
            xk: Key tensor
            cos_sin_cache: Cosine and sine cache for rotary embedding

        Returns:
            Tuple of (xq, xk) with rotary embedding applied
        """
        n = xq.size(1)
        seq_len = cos_sin_cache.size(0)

        scratch_key = self._scratch_key(xq.device) if xq.device == xk.device else None
        cos, sin = cos_sin_cache.real, cos_sin_cache.imag
        # Each rotation materializes its own result before the next one reuses the scratch.
        xq_rotated = self._rotate(xq, seq_len, n, cos, sin, scratch_key)
        xk_rotated = self._rotate(xk, seq_len, n, cos, sin, scratch_key)

        # Concatenate rotated part with remaining part if any
        if xq.size(0) > seq_len:
            xq = torch.cat([xq_rotated, xq[seq_len:]], dim=0)
            xk = torch.cat([xk_rotated, xk[seq_len:]], dim=0)
        else:
            xq = xq_rotated
            xk = xk_rotated

        return xq.to(self.infer_dtype), xk.to(self.infer_dtype)
