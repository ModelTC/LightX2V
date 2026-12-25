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

MULTI_IMAGE = REF2AV | {
    "reference_roles": Argument(type=list[str], help="One role per picture, in order. Repeat a role for different views of the same subject."),
}
SUBJECT_REPLACE = MULTI_IMAGE | {
    "guide_scale": Argument(type=float, input_info_default=1.0, gt=0, le=1, help="Spatial scale of the source video. Full resolution is required for edit_range."),
    "edit_range": Argument(type=list[int], help="Change only frames in [start, end) on the 24 fps timeline. Omit to edit the full clip."),
}

REMAKE = MULTI_IMAGE | {
    "guide_scale": Argument(type=float, input_info_default=0.5, gt=0, le=1, help="Spatial scale of the storyboard video relative to the output. Reduce to weaken source details."),
}

SPECS = {
    "minimax_h3_animate": MultiTaskSpec({"ref2av": REF2AV}, context=VIDEO),
    "minimax_h3_replace": MultiTaskSpec({"ref2av": REF2AV}, context=VIDEO),
    "minimax_h3_subject_replace": MultiTaskSpec({"ref2av": SUBJECT_REPLACE}, context=VIDEO),
    "minimax_h3_remake": MultiTaskSpec({"ref2av": REMAKE}, context=VIDEO),
}
