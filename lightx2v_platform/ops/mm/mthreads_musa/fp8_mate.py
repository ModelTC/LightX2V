# SPDX-License-Identifier: Apache-2.0
"""MATE W8A8 with [out, in] weights and one FP32 scale per 128x128 block."""

from lightx2v.common.ops.mm.mm_weight import MMWeightQuantTemplate
from lightx2v_platform.ops.magi2.mthreads_musa.kernels import fp8_mate_linear


class MMWeightFp8Mate(MMWeightQuantTemplate):
    fp8_blockwise = True

    def __init__(self, weight_name, bias_name=None, **kwargs):
        super().__init__(weight_name, bias_name, **kwargs)
        self.weight_need_transpose = False
        self.scale_force_fp32 = True
        self.load_func = self.load_quantized

    @staticmethod
    def modality_scale_shape(out_features: int, in_features: int) -> tuple[int, int]:
        if out_features % 128 or in_features % 128:
            raise ValueError("fp8-mate requires 128-aligned per-modality projections")
        return out_features // 128, in_features // 128

    def apply(self, input_tensor):
        out = fp8_mate_linear(input_tensor, self._get_actual_weight(), self.weight_scale)
        bias = self._get_actual_bias()
        if bias is not None:
            out.add_(bias)
        return self.add_lora(out, input_tensor) if self.has_lora_branch else out
