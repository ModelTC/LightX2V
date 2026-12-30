import math

from PIL import Image
from torchvision.transforms import functional as TF

from lightx2v_train.utils.registry import SAMPLE_PROCESSOR_REGISTER


@SAMPLE_PROCESSOR_REGISTER("z_image_turbo")
class ZImageDataProcessor:
    image_mode = "RGBA"
    # (width, height), in the same bucket order as the reference sampler.
    resolutions = (
        (1024, 1024),
        (1152, 896),
        (896, 1152),
        (1152, 864),
        (864, 1152),
        (1248, 832),
        (832, 1248),
        (1280, 720),
        (720, 1280),
        (1344, 576),
        (576, 1344),
    )

    def __init__(self, config):
        self.unconditional_prompt = config["model"].get("unconditional_prompt", " ")

    @classmethod
    def training_size(cls, width, height):
        ratio = math.log(width / height)
        return min(cls.resolutions, key=lambda size: abs(ratio - math.log(size[0] / size[1])))

    def infer_target_size(self, sample, default_height, default_width):
        meta = sample["meta"]
        height = int(meta.get("target_height", default_height))
        width = int(meta.get("target_width", default_width))
        if min(height, width) <= 0 or height % 16 or width % 16:
            raise ValueError("Z-Image inference dimensions must be positive multiples of 16.")
        return height, width

    def __call__(self, sample):
        inputs, meta = sample["inputs"], sample["meta"]
        image = inputs.pop("target_image", None)
        if image is None:
            return sample
        if "target_width" not in meta or "target_height" not in meta:
            raise ValueError("A Z-Image reference requires both target_width and target_height.")
        if "A" in image.getbands():
            canvas = Image.new("RGB", image.size, "white")
            canvas.paste(image, mask=image.getchannel("A"))
            image = canvas
        width, height = meta["target_width"], meta["target_height"]
        scale = max(width / image.width, height / image.height)
        # D-OPSD truncates scaled dimensions, while the shared helper rounds.
        size = int(image.width * scale), int(image.height * scale)
        resized = image.resize(size, resample=Image.Resampling.BICUBIC)
        x, y = (size[0] - width) // 2, (size[1] - height) // 2
        crop = resized.crop((x, y, x + width, y + height))
        inputs["target_pixel_values"] = TF.normalize(TF.to_tensor(crop), [0.5] * 3, [0.5] * 3)
        return sample
