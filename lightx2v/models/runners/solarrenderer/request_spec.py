from lightx2v.models.runners.request_args import COMMON, VIDEO_OUTPUT
from lightx2v.utils.request_spec import Argument, RequestSpec

SPECS = {
    "solarrenderer": RequestSpec(
        {
            "v2v": dict(
                COMMON | VIDEO_OUTPUT,
                prompt=Argument(input_info_default="", help="SolarRenderer six-part rendering prompt."),
                video_path=Argument(help="Frame-aligned structure video."),
                image_path=Argument(input_info_default="", help="Optional first frame in the desired appearance."),
            ),
        }
    ),
}
