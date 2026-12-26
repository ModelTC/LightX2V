import ctypes

import torch

from lightx2v_platform.ops.rope.hymotion import NativeHYMotionRope
from lightx2v_platform.registry_factory import PLATFORM_ROPE_REGISTER


@PLATFORM_ROPE_REGISTER("hymotion_mlu_rope")
class HYMotionMluRope(NativeHYMotionRope):
    symbol = "launch_pairs"
    argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]

    def prepare_freqs(self, freqs, rotary_dim=None):
        cos, sin = freqs
        signed = sin.clone()
        signed[:, ::2].neg_()
        # Each flattened CFG token has a row of cosine and signed sine coefficients.
        return torch.cat((cos, signed), dim=1).repeat(2, 1)

    def launch(self, q, k, table, oq, ok):
        tokens = q.shape[0] * q.shape[1]
        if table.shape != (tokens, 128) or table.device != q.device or table.dtype != torch.float32 or not table.is_contiguous():
            raise ValueError("Invalid MLU RoPE coefficient table")
        stream = torch.mlu.current_stream().mlu_stream
        return self.kernel(q.data_ptr(), k.data_ptr(), table.data_ptr(), oq.data_ptr(), ok.data_ptr(), tokens, stream)
