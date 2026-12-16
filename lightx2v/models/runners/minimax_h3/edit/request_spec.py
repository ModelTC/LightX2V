from lightx2v.models.runners.minimax_h3.edit.config import EDIT_MODELS
from lightx2v.models.runners.request_args import COMMON, VIDEO
from lightx2v.utils.request_spec import Argument, MultiTaskSpec

REF2AV = COMMON | {
    "prompt": Argument(input_info_default="", help="Edit instructions shared by all windows."),
    "window_prompts": Argument(type=list[str], help="One complete prompt per window, in playback order. Overrides the shared prompt."),
    "num_frames": Argument(type=int, ge=1, help="Limit the edit to this many frames at 24 fps. Omit to edit the full video."),
    "size": Argument(input_info_default=[], type=list[int], help="Output height and width. Defaults to the 768p H3 canvas for the source aspect ratio."),
    "image_path": Argument(input_info_default=[], type=list[str], help="Reference images, in the prompt's Picture order."),
    "video_path": Argument(input_info_default=[], type=list[str], help="One unprocessed source video."),
    "audio_path": Argument(input_info_default=[], type=list[str], help="Optional reference audio paths."),
}

SPECS = dict.fromkeys(EDIT_MODELS, MultiTaskSpec({"ref2av": REF2AV}, context=VIDEO))
