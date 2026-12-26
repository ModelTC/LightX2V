# SPDX-License-Identifier: Apache-2.0
"""Request argument specifications for MAGI-2 T2AV and TI2V tasks."""

from lightx2v.models.runners.request_args import COMMON, PROMPT, VIDEO, VIDEO_OUTPUT
from lightx2v.utils.request_spec import Argument, MultiTaskSpec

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

REQUEST = COMMON | PROMPT | VIDEO_OUTPUT | MAGI2_COMMON

SPECS = {
    "magi2": MultiTaskSpec(
        {
            "t2av": dict(REQUEST),
            "i2av": dict(
                REQUEST,
                image_path=Argument(input_info_default="", help="Input conditioning image path for TI2V."),
            ),
        },
        context=VIDEO,
    ),
}
