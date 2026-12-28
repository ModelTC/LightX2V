"""Read reference images and save RGB pixels, PIL images or OpenCV arrays."""

import os
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

try:  # HEIF support is optional.
    from pillow_heif import register_heif_opener
except ImportError:  # pragma: no cover - environment dependent
    register_heif_opener = None

# Pillow's AVIF decoder and HEIF both accept the generic mif1/msf1 brands.
Image.init()
if register_heif_opener is not None:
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


def resolve_image_output_path(output_path: str | Path, index: int | None = None) -> Path:
    """Default to PNG and number only the filename, preserving the parent directory."""
    path = Path(output_path)
    # Path strips trailing separators, so "results/" could overwrite "results.png".
    if path.name != os.path.basename(output_path) or path.is_dir():
        raise IsADirectoryError(output_path)
    if not path.suffix:
        path = path.with_suffix(".png")
    if index is not None:
        path = path.with_stem(f"{path.stem}_{index:05d}")
    return path


def save_rgb_image(pixels: np.ndarray, output_path: str | Path, method: str = "opencv") -> None:
    """Save uint8 RGB or RGBA pixels with the selected encoder."""
    if method == "pil":
        image = Image.fromarray(pixels)
    else:
        conversion = cv2.COLOR_RGBA2BGRA if pixels.shape[-1] == 4 else cv2.COLOR_RGB2BGR
        image = cv2.cvtColor(pixels, conversion)
    save_image(image, output_path, method)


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
