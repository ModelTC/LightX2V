"""Read reference images and write prepared PIL images or OpenCV arrays."""

from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

# Pillow's AVIF decoder and HEIF both accept the generic mif1/msf1 brands.
Image.init()
register_heif_opener()


def load_rgb_image(source) -> Image.Image:
    """Read an oriented RGB image, preserving the position of caller-owned streams."""
    with ExitStack() as stack:
        if hasattr(source, "read"):
            try:
                position = source.tell()
                source.seek(0)
            except (AttributeError, OSError):
                source = BytesIO(source.read())
            else:
                stack.callback(source.seek, position)
        if isinstance(source, Image.Image):
            image = ImageOps.exif_transpose(source)
        else:
            # Only images opened here can be reoriented without a full copy.
            image = stack.enter_context(Image.open(source))
            ImageOps.exif_transpose(image, in_place=True)
        return image if image.mode == "RGB" else image.convert("RGB")


def validate_save_image_method(method: str) -> None:
    if method not in ("opencv", "pil"):
        raise ValueError(f"Unsupported save_image_method: {method!r}; expected 'opencv' or 'pil'.")


def sync_image_format(path: str | None) -> str:
    suffix = Path(path or "").suffix.lower()
    try:
        return {"": "png", ".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp"}[suffix]
    except KeyError:
        raise ValueError(f"Unsupported synchronous image extension {suffix!r}. Use .png, .jpg, .jpeg or .webp.") from None


def prepare_opencv_image(image: np.ndarray, suffix: str, quality: int | None) -> tuple[np.ndarray, list[int]]:
    """Prepare pixels and codec parameters for imwrite and imencode."""
    flag = {".jpg": cv2.IMWRITE_JPEG_QUALITY, ".jpeg": cv2.IMWRITE_JPEG_QUALITY, ".webp": cv2.IMWRITE_WEBP_QUALITY}.get(suffix)
    params = [flag, quality] if flag is not None and quality is not None else []
    if flag is not None and image.dtype == np.uint16 and image.ndim == 3 and image.shape[-1] > 1:
        # Preserve the high bits for the 8-bit JPEG and WebP encoders.
        image = (image >> 8).astype(np.uint8)
    return image, params


def save_image(image: Image.Image | np.ndarray, output_path: str | Path, method: str = "opencv", *, quality: int | None = None) -> None:
    """Write a PIL image for ``pil`` or a uint8 BGR/BGRA/gray array for ``opencv``.

    The caller owns image preparation and profiling from Tensor to file.
    """
    validate_save_image_method(method)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if method == "pil":
        options = {"quality": quality} if quality is not None and suffix in (".jpg", ".jpeg", ".webp") else {}
        image.save(path, **options)
    else:
        image, params = prepare_opencv_image(image, suffix, quality)
        if not cv2.imwrite(str(path), image, params):
            raise RuntimeError(f"Failed to save image to: {path}")
