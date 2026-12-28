# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 dense MLP fusion for MUSA."""

from .kernels import _modality_fp8_blockwise_gemm_prequant, swiglu7_fp8_1x128


def dense_mlp(default, rms_norm):
    """Fuse activation and quantization only for independent FP8 modality projections."""

    def _infer_dense_mlp(self, mlp_w, x, modality_ids, *, pre_normed=False):
        down = mlp_w.down_proj
        if down.linears is None or not getattr(down.linears[0], "fp8_blockwise", False) or any(mm.has_lora_branch for mm in down.linears):
            return default(self, mlp_w, x, modality_ids, pre_normed=pre_normed)
        h = x if pre_normed else rms_norm(x, mlp_w.pre_norm.weight, num_modality=mlp_w.num_modality, modality_ids=modality_ids, eps=mlp_w.pre_norm.eps)
        hq, hs = swiglu7_fp8_1x128(mlp_w.up_gate_proj.apply(h, modality_ids))
        return _modality_fp8_blockwise_gemm_prequant(hq, hs, down.actual_weights, down.fp8_scales, modality_ids, h.dtype)

    return _infer_dense_mlp
