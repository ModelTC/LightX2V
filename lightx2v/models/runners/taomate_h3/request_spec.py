from lightx2v.models.runners.request_args import COMMON, VIDEO, VIDEO_OUTPUT, Argument, MultiTaskSpec

SPECS = {
    "taomate_h3": MultiTaskSpec(
        {
            "t2av": dict(
                COMMON | VIDEO_OUTPUT,
                prompt=Argument(input_info_default="", help="Text prompt."),
            )
        },
        context=VIDEO,
    ),
}
