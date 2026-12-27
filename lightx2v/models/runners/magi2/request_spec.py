# SPDX-License-Identifier: Apache-2.0
"""Request argument specifications for MAGI-2 T2AV and TI2V tasks."""

from lightx2v.models.runners.request_args import COMMON, PROMPT, VIDEO, Argument, MultiTaskSpec

MAGI2_COMMON = {
    "infer_steps": Argument(type=int, gt=0, strict=True, input_info_default=100, help="Preview Stage 1 denoising steps."),
    "refiner_steps": Argument(type=int, gt=0, strict=True, input_info_default=5, help="Refiner Stage 2 denoising steps."),
    "guidance_scale": Argument(type=float, ge=1.0, input_info_default=5.0, help="Preview video classifier-free guidance scale."),
    "audio_guidance_scale": Argument(type=float, ge=1.0, input_info_default=7.0, help="Preview audio classifier-free guidance scale."),
    "skimmed_guidance_scale": Argument(type=float, ge=1.0, input_info_default=3.0, help="Skimmed CFG scale for Preview."),
    "use_skimmed_guidance": Argument(type=bool, input_info_default=False, help="Enable skimmed guidance in Preview Stage 1."),
    "refiner_guidance_scale": Argument(type=float, ge=1.0, input_info_default=2.0, help="Refiner Stage 2 guidance scale."),
    "generate_audio": Argument(type=bool, input_info_default=True, help="Jointly generate and mux stereo audio."),
    "enable_refiner": Argument(type=bool, input_info_default=True, help="Run Stage 2 Refiner when output size != preview_size."),
    "preview_size": Argument(type=list[int], input_info_default=[512, 896], help="Stage 1 preview size [HEIGHT, WIDTH]."),
}

BASE_INPUTS = {
    **COMMON,
    "prompt": PROMPT["prompt"],
    "size": VIDEO["size"],
    "seconds": Argument(type=float, gt=0, input_info_default=10.0, help="Duration in seconds, rounded up to the VAE frame grid."),
    "infer_steps": Argument(type=int, gt=0, strict=True, input_info_default=16, help="Joint audio/video Euler steps."),
    "num_samples": Argument(type=int, gt=0, strict=True, input_info_default=1, help="Independent pipeline samples with consecutive seeds."),
    "reference_groups": Argument(type=list[dict[str, str]], input_info_default=[], help="Ordered reference images, videos and audio tracks as a JSON list."),
}


class Magi2Spec(MultiTaskSpec):
    def get_arguments(self, config, task):
        inputs = BASE_INPUTS if "base_ckpt" in config else VIDEO | MAGI2_COMMON
        return inputs | super().get_arguments(config, task)


SPECS = {
    "magi2": Magi2Spec(
        {
            "t2av": {},
            "i2av": {"image_path": Argument(input_info_default="", help="Input conditioning image path.")},
        }
    ),
}
