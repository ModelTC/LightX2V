from lightx2v.models.runners.request_args import IMAGE, Argument, RequestSpec

SPECS = {
    "qwen_image": RequestSpec(
        {
            "t2i": IMAGE,
            "i2i": dict(
                IMAGE,
                i2i_denoise_strength=Argument(type=float, fixed_when=lambda config: config.get("layered"), help="Image edit strength in [0, 1]; 0 preserves the input and 1 redraws it."),
                image_path=Argument(input_info_default=[], type=list[str], help="Input image paths."),
            ),
        }
    ),
}
