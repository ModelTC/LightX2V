# SPDX-License-Identifier: Apache-2.0
"""Request argument specifications for official MAGI-2 (`magi2`) and MAGI-2-preview (`magi2-preview`)."""

from lightx2v.models.networks.magi2.output_spec import MAGI2_FPS, MAGI2_FRAME_RATES, MAGI2_SIZES
from lightx2v.models.runners.request_args import COMMON, PROMPT, VIDEO, VIDEO_OUTPUT, Argument, MultiTaskSpec, without

# ---------------------------------------------------------------------------
# MAGI-2-preview (`model_cls="magi2-preview"`)
# ---------------------------------------------------------------------------

MAGI2_PREVIEW_COMMON = {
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

PREVIEW_REQUEST = COMMON | PROMPT | VIDEO_OUTPUT | MAGI2_PREVIEW_COMMON

# ---------------------------------------------------------------------------
# Official MAGI-2 (`model_cls="magi2"`)
# ---------------------------------------------------------------------------

MAGI2_OFFICIAL_COMMON = {
    "prompt": PROMPT["prompt"],
    "prompt_file": Argument(input_info_default="", server=False, help="Optional path to a UTF-8 file containing the prompt."),
    "seconds": Argument(type=float, gt=0.0, input_info_default=10.0, help="Generated clip duration in seconds."),
    "resolution": Argument(choices=list(MAGI2_SIZES), input_info_default="720p", help="Output resolution preset (default 720p)."),
    "fps": Argument(type=float, choices=list(MAGI2_FRAME_RATES), input_info_default=MAGI2_FPS, help="Generated video frame rate (default 25 fps)."),
    "aspect_ratio": Argument(
        type=str,
        choices=list(MAGI2_SIZES["720p"]),
        input_info_default="16:9",
        help="Output aspect ratio preset (overridden if size [H, W] is specified).",
    ),
    "infer_steps": Argument(type=int, gt=0, strict=True, input_info_default=16, help="Euler denoising steps."),
    "progressive_resolution": Argument(type=bool, input_info_default=False, help="Run 16 steps at 540p, resize in pixel space and refine at 720p for the last 4 steps, all at 25 fps."),
    "video_shift": Argument(type=float, gt=0.0, input_info_default=7.0, help="Flow-matching shift for video schedule."),
    "audio_shift": Argument(type=float, gt=0.0, input_info_default=3.0, help="Flow-matching shift for audio schedule."),
    "generate_audio": Argument(type=bool, input_info_default=True, help="Jointly generate and mux 44.1 kHz stereo audio."),
    "video_decoder": Argument(
        type=str,
        choices=["turbo", "wan"],
        input_info_default="turbo",
        help="Video decoder backend ('turbo' for Turbo-VAED, 'wan' for Wan2.2 VAE).",
    ),
    "reference_groups": Argument(
        type=str | list[dict],
        input_info_default=[],
        help="JSON list/file of {image_path} | {video_path[, audio_path]} | {audio_path}. The HTTP API accepts server paths, HTTP(S) URLs, raw Base64 or data:image/...;base64,... for image_path.",
    ),
}

OFFICIAL_REQUEST = COMMON | without(VIDEO_OUTPUT, "num_frames") | MAGI2_OFFICIAL_COMMON

SPECS = {
    "magi2": MultiTaskSpec(
        {
            "t2av": dict(OFFICIAL_REQUEST),
            "i2av": dict(
                OFFICIAL_REQUEST,
                image_path=Argument(input_info_default="", help="First-frame image path (or base64) for image-to-audio-video."),
            ),
        },
        context=VIDEO,
    ),
    "magi2-preview": MultiTaskSpec(
        {
            "t2av": dict(PREVIEW_REQUEST),
            "i2av": dict(
                PREVIEW_REQUEST,
                image_path=Argument(input_info_default="", help="Input conditioning image path for MAGI-2-preview TI2V."),
            ),
        },
        context=VIDEO,
    ),
}
