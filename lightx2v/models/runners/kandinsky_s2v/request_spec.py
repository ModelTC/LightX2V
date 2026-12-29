from lightx2v.models.runners.request_args import COMMON, Argument, RequestSpec

SPECS = {
    "kandinsky_s2v": RequestSpec(
        {
            "s2v": dict(
                COMMON,
                prompt=Argument(input_info_default="", help="Text prompt. Blank selects the reference talking-head prompt."),
                negative_prompt=Argument(input_info_default="", help="Negative prompt for base checkpoints. Blank uses the reference default."),
                image_path=Argument(input_info_default="", help="Reference image of the speaker."),
                audio_path=Argument(input_info_default="", help="Driving speech track."),
                num_chunks=Argument(type=int, ge=1, strict=True, help="Number of 5 s chunks, at most the chunks that cover the speech track. Defaults to all of them."),
                size=Argument(
                    input_info_default=[],
                    type=list[int],
                    help="Output size HEIGHT WIDTH: 512 512, 768 512 or 512 768. Defaults to the one closest to the reference image's aspect ratio.",
                ),
            )
        }
    )
}
