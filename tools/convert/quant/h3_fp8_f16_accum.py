"""MiniMax-H3 checkpoint policy for FP8 GEMM with FP16 accumulation."""

from lightx2v.common.checkpoint.quantized import H3_QUANTIZATION_PROFILE, fp8_checkpoint_metadata, quantize_fp8_weight
from lightx2v.models.networks.minimax_h3 import H3_PROJECTION_SUFFIXES

# DiT has 50 x (six main projections + AdaLN); VAE has 36 x six projections + proj_out.
_EXPECTED_QUANTIZED_COUNTS = {
    "h3": 350,
    "h3_video_vae_decoder": 217,
}
_EXPECTED_QMAX14_COUNTS = {
    "h3": 300,
    "h3_video_vae_decoder": 216,
}


class H3FP8F16AccumQuantization:
    """Assign qmax14 only to H3 projections using FP16 accumulation."""

    def __init__(self, model_type):
        if model_type not in _EXPECTED_QUANTIZED_COUNTS:
            raise ValueError(f"{H3_QUANTIZATION_PROFILE} does not support model_type={model_type!r}")
        self.model_type = model_type
        self.quantized_count = 0
        self.qmax14_count = 0

    @property
    def metadata(self):
        return {"format": "pt", **fp8_checkpoint_metadata(H3_QUANTIZATION_PROFILE)}

    def quantize_weight(self, name, weight, default_quantize):
        projection_name = name.removesuffix(".weight")
        uses_reduced_range = projection_name.endswith(H3_PROJECTION_SUFFIXES)
        self.quantized_count += 1
        if not uses_reduced_range:
            return default_quantize(weight)

        quantized, scales = quantize_fp8_weight(weight)
        self.qmax14_count += 1
        return quantized, scales, {}

    def validate(self):
        expected_quantized = _EXPECTED_QUANTIZED_COUNTS[self.model_type]
        expected_qmax14 = _EXPECTED_QMAX14_COUNTS[self.model_type]
        if self.quantized_count != expected_quantized or self.qmax14_count != expected_qmax14:
            raise ValueError(f"Unexpected {self.model_type} FP8 conversion coverage: quantized={self.quantized_count}/{expected_quantized}, qmax14={self.qmax14_count}/{expected_qmax14}")
