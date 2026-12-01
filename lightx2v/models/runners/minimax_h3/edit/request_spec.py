from lightx2v.models.runners.request_args import COMMON, VIDEO, VIDEO_OUTPUT
from lightx2v.utils.request_spec import Argument, MultiTaskSpec

MAX_GUIDE_FRAMES = 345

_REMAKE_REQUEST = VIDEO | {
    "image_path": Argument(help="Edited first frame."),
    "video_path": Argument(help="Optional video supplying the soundtrack."),
    "audio_path": Argument(help="Optional soundtrack overriding the source video's audio."),
}

_GUIDE_ARGUMENTS = {
    "swap": {
        "image_path": Argument(help="Portrait of the replacement head."),
        "num_frames": Argument(type=int, ge=22, le=MAX_GUIDE_FRAMES, help="Frame count on the 17n+5 grid. Defaults to the aligned source duration, up to 15 seconds."),
    },
    "removal": {
        "image_path": Argument(help="Clean first frame with the person removed."),
        "video_path": Argument(help="Source video with the target person masked in green."),
    },
}


class MiniMaxH3EditSpec(MultiTaskSpec):
    def get_tasks(self, config):
        return ("i2av", "fl2av") if config["edit_mode"] == "remake" else ("ref2av",)

    def get_arguments(self, config, task):
        arguments = super().get_arguments(config, task)
        if task == "ref2av":
            arguments.update(_GUIDE_ARGUMENTS[config["edit_mode"]])
        return arguments


SPECS = {
    "minimax_h3_edit": MiniMaxH3EditSpec(
        {
            "i2av": _REMAKE_REQUEST,
            "fl2av": dict(_REMAKE_REQUEST, last_frame_path=Argument(help="Edited last frame.")),
            "ref2av": dict(
                COMMON | VIDEO_OUTPUT,
                prompt=Argument(input_info_default="", help="Additional instructions for the edit."),
                video_path=Argument(help="Source video."),
            ),
        },
        context=VIDEO,
    ),
}
