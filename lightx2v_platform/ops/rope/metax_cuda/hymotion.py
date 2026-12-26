import ctypes

import torch

from lightx2v_platform.ops.rope.hymotion import NativeHYMotionRope
from lightx2v_platform.registry_factory import PLATFORM_ROPE_REGISTER


@PLATFORM_ROPE_REGISTER("hymotion_metax_rope")
class HYMotionMetaxRope(NativeHYMotionRope):
    symbol = "hy_rotate"
    argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

    def launch(self, q, k, freqs, oq, ok):
        batch, length = q.shape[:2]
        cos, sin = freqs
        for table in (cos, sin):
            if table.shape != (length, 64) or table.device != q.device or table.dtype != torch.float32 or not table.is_contiguous():
                raise ValueError("Invalid MetaX RoPE coefficient table")
        stream = torch.cuda.current_stream().cuda_stream
        return self.kernel(q.data_ptr(), k.data_ptr(), cos.data_ptr(), sin.data_ptr(), oq.data_ptr(), ok.data_ptr(), batch, length, stream)
