"""Fused HY-Motion graph operations on Ascend 910B2C."""

import ctypes
from pathlib import Path

import torch
import torch_npu

from lightx2v.utils.registry_factory import RMS_WEIGHT_REGISTER

MOTION = 360
TEXT = 128
TOKENS = MOTION + TEXT
HEADS = 20
HEAD_DIM = 64
WIDTH = HEADS * HEAD_DIM
PAIR = 2  # unconditional and conditional CFG inputs


def build_blocks(weights, freqs, motion_length, text_length):
    library = Path(__file__).with_name("hymotion_fused.so")
    if (motion_length, text_length) != (MOTION, TEXT) or not library.is_file():
        return None
    if not hasattr(torch_npu, "npu_fusion_attention_v3") or not torch.npu.get_device_name().startswith("Ascend910B"):
        return None
    if any(block.num_heads != HEADS or block.feat_dim != WIDTH for block in (*weights.double_blocks, *weights.single_blocks)):
        return None
    # DMA skips the MLP channels in units of 16 BF16 elements.
    if any(block.mlp_hidden_dim % 16 for block in weights.single_blocks) or any(t.shape != (TOKENS, HEAD_DIM) for t in freqs):
        return None
    norms = [norm for block in weights.double_blocks for norm in (block.motion_q_norm, block.motion_k_norm, block.text_q_norm, block.text_k_norm)]
    norms.extend(norm for block in weights.single_blocks for norm in (block.q_norm, block.k_norm))
    if any(not isinstance(getattr(norm, "op", None), RMS_WEIGHT_REGISTER["torch"]) or norm.op.eps != 1e-6 or norm.weight.dtype != torch.float32 or norm.weight.numel() != HEAD_DIM for norm in norms):
        return None
    return AscendBlocks(library, *freqs)


class AscendBlocks:
    def __init__(self, library, cos, sin):
        kernels = ctypes.CDLL(str(library))
        ptr = ctypes.c_void_p
        self.project = kernels.project_qkv
        self.project.argtypes = [ptr] * 9 + [ctypes.c_int] * 3 + [ptr]
        self.project.restype = None
        self.modulate = kernels.modulate_tokens
        self.modulate.argtypes = [ptr] * 5 + [ctypes.c_int] * 3 + [ptr]
        self.modulate.restype = None
        self.cos = cos.float()[:, None, :].expand(-1, HEADS, -1).contiguous()
        self.sin = sin.float()[:, None, :].expand(-1, HEADS, -1).contiguous()
        self.sin[:, :, ::2].neg_()
        # Gather uses byte offsets. Flip the low bit to exchange adjacent FP32 channels.
        self.offsets = ((torch.arange(4 * WIDTH, dtype=torch.int32) ^ 1) * 4).to(cos.device)
        self.mask = None

    def blocked_positions(self, mask):
        # The sampler constructs a fresh, immutable 0/-inf mask per request.
        if mask is not self.mask:
            self.blocked = mask.isneginf()
            self.mask = mask
        return self.blocked

    def _modulate(self, x, y, shift, scale, residual):
        # The kernel reads dense rows and uses the batch stride of the chunked modulation vector.
        if x.dtype != torch.bfloat16 or y.dtype != x.dtype or shift.dtype != x.dtype or scale.dtype != x.dtype:
            raise TypeError("HY-Motion Ascend modulation requires BF16 activations")
        output = torch.empty_like(x, memory_format=torch.contiguous_format)
        args = (x.contiguous(), y.contiguous(), shift, scale, output)
        self.modulate(*(t.data_ptr() for t in args), x.size(1), scale.stride(0), residual, torch.npu.current_stream().npu_stream)
        return output

    def adaptive(self, x, shift, scale):
        return self._modulate(x, x, shift, scale, False)

    def residual(self, x, y, gate):
        return self._modulate(x, y, gate, gate, True)

    def attention(self, mask, *projections):
        # Double-stream blocks write motion and text directly into adjacent regions.
        q, k, v = (self.cos.new_empty((PAIR, TOKENS, HEADS, HEAD_DIM), dtype=torch.bfloat16) for _ in range(3))
        start = 0
        for x, q_norm, k_norm in projections:
            if x.dtype != torch.bfloat16:
                raise TypeError("HY-Motion Ascend QKV requires BF16 projections")
            args = (x.contiguous(), q_norm.weight.contiguous(), k_norm.weight.contiguous(), self.cos, self.sin, self.offsets, q, k, v)
            self.project(*(t.data_ptr() for t in args), x.size(1), x.size(2), start, torch.npu.current_stream().npu_stream)
            start += x.size(1)
        output = torch_npu.npu_fusion_attention_v3(q, k, v, HEADS, "BSND", atten_mask=mask, scale=HEAD_DIM**-0.5, keep_prob=1.0, gen_mask_parallel=False)[0]
        return output.reshape(PAIR, TOKENS, WIDTH)
