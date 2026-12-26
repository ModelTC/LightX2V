from lightx2v.models.runners.request_args import COMMON, PROMPT, VIDEO_OUTPUT, Argument, MultiTaskSpec

SPECS = {
    "magi2_dev": MultiTaskSpec(
        {
            "t2av": COMMON
            | {
                "prompt": PROMPT["prompt"],
                "size": VIDEO_OUTPUT["size"],
                "seconds": Argument(type=float, gt=0, input_info_default=1.0, help="Clip length in seconds at 25 fps."),
                "infer_steps": Argument(type=int, gt=0, strict=True, input_info_default=16, help="Euler steps without CFG."),
            },
        },
    )
}
