"""LTX image and video conditioning and LTX-2.5 limited-range BT.709 output."""

import logging
import math
from collections.abc import Iterator
from contextlib import closing
from io import BytesIO
from itertools import islice

import av
import numpy as np
import torch
from PIL import ExifTags, Image, ImageCms
from einops import rearrange
from tqdm import tqdm

from lightx2v.utils.audio_io import Audio
from lightx2v.utils.video_io import add_x264_stream, atomic_video_output, get_video_size_and_chunks, read_rgb_frames, write_video_chunks

_ORIENTATION_EXIF_KEY = next(key for key, value in ExifTags.TAGS.items() if value == "Orientation")
_ORIENTATION_TO_ROTATION = {3: 180, 6: 270, 8: 90}
_SRGB_PROFILE = ImageCms.createProfile("sRGB")

logger = logging.getLogger(__name__)

_BT709_RGB_TO_YUV = torch.tensor(
    [
        [0.2126, 0.7152, 0.0722],
        [-0.1146, -0.3854, 0.5],
        [0.5, -0.4542, -0.0458],
    ],
    dtype=torch.float32,
)


def resize_aspect_ratio_preserving(image: torch.Tensor, long_side: int) -> torch.Tensor:
    """Resize to the requested long side, preserving HWC or FHWC layout."""
    if long_side <= 0:
        raise ValueError("long_side must be positive")
    height, width = image.shape[-3:-1]
    max_side = max(height, width)
    target_height = max(1, height * long_side // max_side)
    target_width = max(1, width * long_side // max_side)
    resized = resize_and_center_crop(image, target_height, target_width)
    frames = rearrange(resized, "1 c f h w -> f h w c")
    return frames[0] if image.ndim == 3 else frames


def resize_and_center_crop(tensor: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """
    Resize tensor preserving aspect ratio (filling target), then center crop to exact dimensions.
    Args:
        tensor: Input tensor with shape (H, W, C) or (F, H, W, C)
        height: Target height
        width: Target width
    Returns:
        Tensor with shape (1, C, 1, height, width) for 3D input or (1, C, F, height, width) for 4D input
    """
    if tensor.ndim == 3:
        tensor = rearrange(tensor, "h w c -> 1 c h w")
    elif tensor.ndim == 4:
        tensor = rearrange(tensor, "f h w c -> f c h w")
    else:
        raise ValueError(f"Expected input with 3 or 4 dimensions; got shape {tensor.shape}.")

    _, _, src_h, src_w = tensor.shape

    scale = max(height / src_h, width / src_w)
    # Use ceil to avoid floating-point rounding causing new_h/new_w to be
    # slightly smaller than target, which would result in negative crop offsets.
    new_h = math.ceil(src_h * scale)
    new_w = math.ceil(src_w * scale)

    tensor = torch.nn.functional.interpolate(tensor, size=(new_h, new_w), mode="bilinear", align_corners=False)

    crop_top = (new_h - height) // 2
    crop_left = (new_w - width) // 2
    tensor = tensor[:, :, crop_top : crop_top + height, crop_left : crop_left + width]

    tensor = rearrange(tensor, "f c h w -> 1 c f h w")
    return tensor


def decode_image(image_path: str) -> np.ndarray:
    """Load an oriented, sRGB, three-channel uint8 image like LTX upstream."""
    with Image.open(image_path) as source_image:
        image = source_image
        orientation = image.getexif().get(_ORIENTATION_EXIF_KEY)
        if orientation in _ORIENTATION_TO_ROTATION:
            image = image.rotate(_ORIENTATION_TO_ROTATION[orientation], expand=True)

        icc_profile = image.info.get("icc_profile")
        if image.mode == "RGBA":
            image = image.convert("RGB")
        elif image.mode == "LA":
            image = image.convert("L")

        if icc_profile:
            try:
                source_profile = ImageCms.ImageCmsProfile(BytesIO(icc_profile))
                destination_profile = ImageCms.ImageCmsProfile(_SRGB_PROFILE)
                image = ImageCms.profileToProfile(
                    image,
                    source_profile,
                    destination_profile,
                    outputMode="RGB",
                )
            except (ImageCms.PyCMSError, OSError, ValueError) as error:
                logger.warning("Failed to convert image to sRGB: %s", error)
                image = image.convert("RGB")
        else:
            image = image.convert("RGB")
        return np.array(image, dtype=np.uint8)


def _apply_image_crf(image: np.ndarray, crf: int) -> np.ndarray:
    """Match the reference codec round trip, cropping to even sides for YUV420."""
    if crf == 0 or min(image.shape[:2]) < 2:
        return image

    height, width = (size // 2 * 2 for size in image.shape[:2])
    with BytesIO() as buffer:
        with av.open(buffer, "w", format="mp4") as container:
            stream = add_x264_stream(container, 1, width, height, {"crf": str(crf), "preset": "veryfast"})
            frame = av.VideoFrame.from_ndarray(image[:height, :width], format="rgb24").reformat(format="yuv420p")
            container.mux(stream.encode(frame))
            container.mux(stream.encode())
        buffer.seek(0)
        with av.open(buffer) as container:
            return next(container.decode(video=0)).to_ndarray(format="rgb24")


def _condition_frame(image: np.ndarray, height: int, width: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    pixels = torch.from_numpy(image).to(device).float()
    resized = resize_and_center_crop(pixels, height, width)
    return (resized / 127.5 - 1.0).to(dtype)


def load_image_conditioning(
    image_path: str,
    height: int,
    width: int,
    dtype: torch.dtype,
    device: torch.device,
    crf: int,
) -> torch.Tensor:
    image = _apply_image_crf(decode_image(image_path), crf)
    return _condition_frame(image, height, width, dtype, device)


def load_video_conditioning(video_path: str, height: int, width: int, frame_cap: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
    with closing(read_rgb_frames(video_path)) as source:
        frames = [_condition_frame(frame, height, width, dtype, device) for frame in islice(source, frame_cap)]
    return torch.cat(frames, dim=2) if frames else None


def _ltx25_bt709_yuv420p(frames: torch.Tensor) -> torch.Tensor:
    """Convert LTX-2.5 float RGB to limited-range BT.709 I420 on the input device."""
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected LTX-2.5 video chunk [F,H,W,3], got {tuple(frames.shape)}")
    count, height, width, _ = frames.shape
    if height % 2 or width % 2:
        raise ValueError(f"LTX-2.5 YUV420 output requires even height and width, got {tuple(frames.shape)}")

    matrix = _BT709_RGB_TO_YUV.to(device=frames.device, dtype=frames.dtype)
    yuv = (frames @ matrix.T).movedim(-1, 1)
    y = yuv[:, 0]
    uv = torch.nn.functional.avg_pool2d(yuv[:, 1:].contiguous(), kernel_size=2, stride=2)

    # Only the newly computed planes are modified. Pack U followed by V below Y.
    y.mul_(219).add_(16)
    uv.mul_(224).add_(128)
    return torch.cat((y, uv.reshape(count, height // 2, width)), dim=1).clamp_(0, 255).to(torch.uint8)


def encode_video_ltx25(
    video: Iterator[torch.Tensor],
    fps: float,
    audio: Audio | None,
    output_path: str,
    *,
    crf: int,
    preset: str,
) -> None:
    """Encode the float DiffVAE stream with LTX-2.5 color metadata."""
    height, width, chunks = get_video_size_and_chunks(video)

    with atomic_video_output(output_path) as temporary, av.open(temporary, mode="w") as container:
        stream = add_x264_stream(container, fps, width, height, {"crf": str(crf), "preset": preset})
        stream.codec_context.thread_count = 0
        stream.codec_context.thread_type = "FRAME"
        stream.codec_context.colorspace = 1  # AVCOL_SPC_BT709
        stream.codec_context.color_range = 1  # AVCOL_RANGE_MPEG
        write_video_chunks(container, stream, tqdm(map(_ltx25_bt709_yuv420p, chunks)), audio, pixel_format="yuv420p")
