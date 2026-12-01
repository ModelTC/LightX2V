from lightx2v.models.runners.request_args import COMMON, VIDEO, VIDEO_OUTPUT
from lightx2v.utils.request_spec import Argument, MultiTaskSpec

REGENERATION = {
    "draft_steps": Argument(
        type=int,
        gt=0,
        strict=True,
        help="MiniMax-H3: only a positive K smaller than configured infer_steps enables a draft prefix and final velocity projection. Omit or use K >= infer_steps for normal sampling.",
    ),
    "resample_source_video": Argument(help="MiniMax-H3 source video with audio; RGB frames are resized to the target canvas before VAE encoding and regeneration."),
    "resample_start_step": Argument(
        type=int,
        ge=0,
        strict=True,
        help="MiniMax-H3 zero-based regeneration start index in [0,infer_steps]. Defaults to the startup config or 1; 0 runs all steps, infer_steps only decodes the VAE-encoded source.",
    ),
}
REQUEST = COMMON | VIDEO_OUTPUT | REGENERATION


MAX_GUIDE_FRAMES = 345

_EDIT_REQUEST = (
    COMMON
    | VIDEO_OUTPUT
    | {
        "prompt": Argument(input_info_default="", help="Additional instructions for the edit."),
        "video_path": Argument(help="Source video."),
    }
)

_REMAKE_REQUEST = VIDEO | {
    "image_path": Argument(help="Edited first frame."),
    "video_path": Argument(help="Optional video supplying the soundtrack."),
    "audio_path": Argument(help="Optional soundtrack overriding the source video's audio."),
}

EDIT_TASKS = {
    "remake": {
        "i2av": _REMAKE_REQUEST,
        "fl2av": dict(_REMAKE_REQUEST, last_frame_path=Argument(help="Edited last frame.")),
    },
    "head_swap": {
        "ref2av": dict(
            _EDIT_REQUEST,
            image_path=Argument(help="Portrait of the replacement head."),
            num_frames=Argument(type=int, ge=22, le=MAX_GUIDE_FRAMES, help="Frame count on the 17n+5 grid. Defaults to the aligned source duration, up to 15 seconds."),
        ),
    },
    "person_removal": {
        "ref2av": dict(
            _EDIT_REQUEST,
            image_path=Argument(help="Clean first frame with the person removed."),
            video_path=Argument(help="Source video with the target person masked in green."),
        ),
    },
}


class MiniMaxH3Spec(MultiTaskSpec):
    def _task_arguments(self, config):
        mode = config.get("edit_mode")
        return self.tasks if mode is None else EDIT_TASKS[mode]

    def get_tasks(self, config):
        return tuple(self._task_arguments(config))

    def get_arguments(self, config, task):
        return dict(self._task_arguments(config)[task])


SPECS = {
    "minimax_h3": MiniMaxH3Spec(
        {
            "t2av": dict(
                REQUEST,
                prompt=Argument(input_info_default="", help="Text prompt."),
            ),
            "i2av": dict(
                REQUEST,
                image_path=Argument(input_info_default="", help="Input image path."),
                prompt=Argument(input_info_default="", help="Text prompt."),
            ),
            "l2av": dict(
                REQUEST,
                last_frame_path=Argument(input_info_default="", help="Last-frame image path."),
                prompt=Argument(input_info_default="", help="Text prompt."),
            ),
            "fl2av": dict(
                REQUEST,
                image_path=Argument(input_info_default="", help="Input image path."),
                last_frame_path=Argument(input_info_default="", help="Last-frame image path."),
                prompt=Argument(input_info_default="", help="Text prompt."),
            ),
            "ref2av": dict(
                REQUEST,
                audio_path=Argument(input_info_default=[], type=list[str], help="Reference audio paths."),
                image_path=Argument(input_info_default=[], type=list[str], help="Reference image paths."),
                prompt=Argument(input_info_default="", help="Text prompt."),
                video_path=Argument(input_info_default=[], type=list[str], help="Reference video paths."),
            ),
        },
        context=VIDEO,
    ),
}
