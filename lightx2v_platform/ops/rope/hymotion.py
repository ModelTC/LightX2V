"""Interleaved FP32 rotation for HY-Motion-1.0 joint attention."""

import ctypes
from pathlib import Path

import torch


class HYMotionRoPE:
    def __init__(self, platform, rotary):
        self.platform = platform
        self.rotary = rotary
        self.cos = rotary.cos[:488].contiguous()
        self.sin = rotary.sin[:488].contiguous()
        self.device = self.cos.device
        for table in (self.cos, self.sin):
            if table.device != self.device or table.shape != (488, 64) or table.dtype != torch.float32:
                raise ValueError("HY-Motion graph requires matching FP32 rotary tables")
        if platform == "ascend_npu":
            from torch_npu import npu_rotary_mul

            self.rotate = npu_rotary_mul
            return

        if platform not in ("cambricon_mlu", "metax_cuda"):
            raise ValueError(f"Unsupported HY-Motion graph platform {platform}")
        path = Path(__file__).parent / platform / "hymotion_rope.so"
        if not path.is_file():
            target = "mlu" if platform == "cambricon_mlu" else "metax"
            raise FileNotFoundError(f"Missing {path}. Run bash scripts/hymotion/build_rope.sh {target}")
        lib = ctypes.CDLL(str(path))
        if platform == "cambricon_mlu":
            signed = self.sin.clone()
            signed[:, ::2].neg_()
            self.table = torch.cat((self.cos, signed), dim=1).repeat(2, 1).contiguous()
            self.launch = lib.launch_pairs
            self.launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
        else:
            self.launch = lib.hy_rotate
            self.launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.launch.restype = ctypes.c_int

    def __call__(self, rotary, motion_q, motion_k, text_q, text_k):
        q = torch.cat((motion_q, text_q), dim=1).contiguous()
        k = torch.cat((motion_k, text_k), dim=1).contiguous()
        if rotary is not self.rotary or q.shape != k.shape or q.shape != (2, 488, 20, 64):
            raise ValueError("Unexpected HY-Motion rotary layout")
        if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or q.device != self.device or k.device != self.device:
            raise ValueError("Expected BF16 Q/K on the rotary table device")
        if self.platform == "ascend_npu":
            cos = self.cos[None, :, None, :]
            sin = self.sin[None, :, None, :]
            return tuple(self.rotate(x.float(), cos, sin, rotary_mode="interleave").to(x.dtype) for x in (q, k))

        oq, ok = torch.empty_like(q), torch.empty_like(k)
        if self.platform == "cambricon_mlu":
            queue = torch.mlu.current_stream().mlu_stream
            error = self.launch(q.data_ptr(), k.data_ptr(), self.table.data_ptr(), oq.data_ptr(), ok.data_ptr(), 976, queue)
        else:
            queue = torch.cuda.current_stream().cuda_stream
            error = self.launch(q.data_ptr(), k.data_ptr(), self.cos.data_ptr(), self.sin.data_ptr(), oq.data_ptr(), ok.data_ptr(), 2, 488, queue)
        if error:
            raise RuntimeError(f"HY-Motion RoPE launch on {self.platform} failed with code {error}")
        return oq, ok
