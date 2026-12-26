"""Encode the first image returned by a runner directly into the requested format."""

import base64
import os
from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image
from loguru import logger

from lightx2v.utils.image_io import prepare_opencv_image


def _get_png_compression_level() -> int:
    raw = os.getenv("LIGHTX2V_SYNC_PNG_COMPRESSION", "6")
    try:
        level = int(raw)
    except ValueError:
        logger.warning(f"Invalid LIGHTX2V_SYNC_PNG_COMPRESSION={raw}, fallback to 6")
        return 6
    if level < 0 or level > 9:
        logger.warning(f"LIGHTX2V_SYNC_PNG_COMPRESSION={level} out of range [0,9], clamped")
        level = max(0, min(9, level))
    return level


PNG_COMPRESSION_LEVEL = _get_png_compression_level()


def _tensor_to_opencv(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().cpu()
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim != 3:
        raise TypeError(f"Unsupported tensor shape: {tuple(tensor.shape)}")
    if tensor.shape[0] in (1, 3, 4):
        tensor = tensor.permute(1, 2, 0)
    elif tensor.shape[-1] not in (1, 3, 4):
        raise TypeError(f"Unsupported tensor channel layout: {tuple(tensor.shape)}")

    if tensor.is_floating_point():
        if tensor.max() <= 1:
            tensor = (tensor.clamp(0, 1) * 255).round()
        else:
            tensor = tensor.clamp(0, 255).round()
    pixels = tensor.to(torch.uint8).numpy()
    if pixels.shape[-1] == 1:
        return pixels[:, :, 0]
    conversion = cv2.COLOR_RGBA2BGRA if pixels.shape[-1] == 4 else cv2.COLOR_RGB2BGR
    return cv2.cvtColor(pixels, conversion)


def encode_pipeline_image(result, image_format: str, quality: int | None) -> bytes:
    while isinstance(result, (dict, list, tuple)):
        if isinstance(result, dict):
            # Image restoration runners can return their frame under "video".
            result = result.get("images", result.get("image", result.get("video")))
        else:
            result = result[0] if result else None

    if isinstance(result, torch.Tensor):
        result = _tensor_to_opencv(result)
    if isinstance(result, np.ndarray):
        suffix = f".{image_format}"
        pixels, params = prepare_opencv_image(result, suffix, quality)
        success, encoded = cv2.imencode(suffix, pixels, params)
        if not success:
            raise RuntimeError(f"Failed to encode {pixels.shape} {pixels.dtype} image as {image_format}")
        return encoded.tobytes()

    if isinstance(result, str):
        result = Image.open(BytesIO(base64.b64decode(result)))
    if isinstance(result, Image.Image):
        options = {}
        if image_format == "png":
            options["compress_level"] = PNG_COMPRESSION_LEVEL
        elif quality is not None:
            options["quality"] = quality
        if image_format == "jpeg" and result.mode not in ("RGB", "L", "CMYK"):
            result = result.convert("RGB")
        elif image_format == "png" and result.mode not in ("RGB", "RGBA", "L", "LA", "P"):
            result = result.convert("RGB")
        buffer = BytesIO()
        result.save(buffer, format=image_format, **options)
        return buffer.getvalue()
    raise TypeError(f"Expected an image from the runner, got {type(result).__name__}")
