from lightx2v.models.runners.request_args import IMAGE, without
from lightx2v.utils.request_spec import RequestSpec

SPECS = {
    "moss_image": RequestSpec({"t2i": without(IMAGE, "aspect_ratio")}),
}
