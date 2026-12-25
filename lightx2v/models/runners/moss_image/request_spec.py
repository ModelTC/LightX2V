from lightx2v.models.runners.request_args import IMAGE, RequestSpec, without

SPECS = {
    "moss_image": RequestSpec({"t2i": without(IMAGE, "aspect_ratio")}),
}
