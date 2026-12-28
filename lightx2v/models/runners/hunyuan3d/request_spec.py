from lightx2v.models.runners.request_args import COMMON, Argument, RequestSpec, without

SPECS = {
    "hunyuan3d": RequestSpec(
        {
            "i23d": dict(
                without(COMMON, "return_result_tensor"),
                image_path=Argument(input_info_default="", help="Input image path."),
            )
        }
    ),
}
