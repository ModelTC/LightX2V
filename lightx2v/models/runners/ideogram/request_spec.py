from lightx2v.models.runners.request_args import IMAGE, without
from lightx2v.utils.request_spec import Argument, MultiTaskSpec

GENERATION = without(IMAGE, "negative_prompt", "aspect_ratio")

SPECS = {
    "ideogram": MultiTaskSpec(
        {
            "t2i": GENERATION,
            "i2i": dict(
                GENERATION,
                image_path=Argument(type=list[str], input_info_default=[], help="One or more reference images in prompt order."),
                snapback=Argument(type=bool, input_info_default=True, help="Restore unchanged pixels for edits matching the first reference size."),
            ),
        }
    )
}
