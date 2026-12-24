from lightx2v.models.runners.request_args import IMAGE
from lightx2v.utils.request_spec import Argument, RequestSpec


class MiniMaxH3ImageSpec(RequestSpec):
    def get_tasks(self, config):
        return super().get_tasks(config) if config.get("task") is not None else tuple(self.tasks)


H3_IMAGE = dict(IMAGE, quality=Argument(type=int, strict=True, ge=0, le=100, help="JPEG/WebP quality from 0 to 100. Omit to use the encoder default. Ignored for PNG."))

SPECS = {
    "minimax_h3_image": MiniMaxH3ImageSpec(
        {
            "t2i": H3_IMAGE,
            "i2i": dict(
                H3_IMAGE,
                image_path=Argument(input_info_default=[], type=list[str], help="Reference image paths in prompt order, up to 16 images."),
            ),
        }
    ),
}
