import os
import random
import subprocess
from pathlib import Path
from typing import Optional

import imageio
import imageio_ffmpeg as ffmpeg
import numpy as np
import safetensors
import torch
import torch.distributed as dist
import torchvision.transforms.functional as TF
from PIL import Image
from loguru import logger
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize

from lightx2v.utils.model_paths import check_path_exists, find_torch_model_path, validate_config_paths  # noqa: F401
from lightx2v.utils.parallel import sync_rank_errors
from lightx2v.utils.video_io import atomic_video_output, write_muxed_mp4, write_rgb_video
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def seed_all(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_device_module.manual_seed(seed)
    if hasattr(torch_device_module, "manual_seed_all"):
        torch_device_module.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def wan_vae_to_comfy(vae_output: torch.Tensor) -> torch.Tensor:
    """Normalize BCHW or BCTHW in place and return NHWC frames."""
    vae_output.add_(1.0).mul_(0.5).clamp_(0.0, 1.0)

    if vae_output.ndim == 5:
        return vae_output.permute(0, 2, 3, 4, 1).flatten(0, 1)
    return vae_output.permute(0, 2, 3, 1)


def save_to_video(
    images: torch.Tensor,
    output_path: str | Path,
    fps: float = 24.0,
    method: str = "imageio",
    lossless: bool = False,
    output_pix_fmt: Optional[str] = "yuv420p",
    audio_path: str | Path | None = None,
) -> None:
    """
    Save ComfyUI Image tensor to video file

    Args:
        images: RGB [N, H, W, C] tensor, uint8 pixels or floats in [0, 1]
        output_path: Path to save the video
        fps: Frames per second
        method: "imageio" uses ImageIO for image formats. "ffmpeg" forces FFmpeg.
            Video files always use FFmpeg directly to check the encoder's exit status.
        lossless: Whether to use lossless encoding with FFmpeg
        output_pix_fmt: Pixel format for FFmpeg output
        audio_path: Optional audio to mux with method="ffmpeg"
    """
    assert images.dim() == 4 and images.shape[-1] == 3, "Input must be [N, H, W, C] with C=3"
    if method not in ("imageio", "ffmpeg"):
        raise ValueError(f"Unknown save method: {method}")
    if method == "imageio" and audio_path is not None:
        raise ValueError("Muxing audio requires the ffmpeg method")

    with atomic_video_output(output_path) as temporary:
        pixels = images if images.dtype == torch.uint8 else (images * 255).clamp_(0, 255).to(torch.uint8)
        frames = pixels.cpu().numpy()
        image_format = Image.registered_extensions().get(temporary.suffix.lower())
        # Pillow also registers read-only video formats such as MPEG.
        if method == "imageio" and image_format in Image.SAVE:
            imageio.mimsave(temporary, frames, duration=round(1000 / fps))
        else:
            write_rgb_video(frames, temporary, fps, ffmpeg_exe=ffmpeg.get_ffmpeg_exe(), lossless=lossless, output_pix_fmt=output_pix_fmt or "yuv420p", audio_path=audio_path)


def mux_audio_from_video(
    source_video_path: str,
    target_video_path: str | Path,
    output_path: Optional[str] = None,
    prefer_copy: bool = True,
    trim_to_shortest: bool = True,
    *,
    audio_map: str | None = "1:a?",
) -> str | Path | None:
    """Mux audio from source_video_path into target_video_path.

    Args:
        source_video_path: Video file that contains the audio to copy.
        target_video_path: Video file that contains the video stream to keep.
        output_path: Optional output path. Defaults to target_video_path (in-place replace).
        prefer_copy: If True, try stream copy for audio first, then fallback to AAC re-encode.
        trim_to_shortest: End the output when its shortest stream ends.
        audio_map: FFmpeg stream selector for the audio input. None lets FFmpeg select the default track.

    Returns:
        The output path on success, or None when optional audio cannot be muxed.
    """
    for path in (source_video_path, target_video_path):
        if not os.path.isfile(path):
            logger.warning(f"File not found, skip audio mux: {path}")
            return None

    output_path = output_path or target_video_path
    try:
        with atomic_video_output(output_path) as temporary:
            write_muxed_mp4(target_video_path, source_video_path, temporary, audio_map=audio_map, prefer_copy=prefer_copy, trim_to_shortest=trim_to_shortest)
    except subprocess.CalledProcessError as exc:
        logger.warning("Audio mux failed, keeping original video: {}", exc.stderr.decode(errors="replace"))
        return None
    return output_path


def _read_weights(checkpoint_path, remove_key, include_keys):
    def selected(key):
        if include_keys:
            return any(part in key for part in include_keys)
        return not remove_key or remove_key not in key

    path = Path(checkpoint_path)
    logger.info(f"Loading weights from {path}")
    if path.suffix in (".pt", ".pth", ".tar"):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        # Wan-Animate-2 training checkpoints also contain optimizer state.
        if isinstance(weights.get("model_state"), dict):
            weights = weights["model_state"]
        return {key: tensor for key, tensor in weights.items() if selected(key)}

    if path.is_dir():
        files = (file for file in path.iterdir() if file.name.endswith(".safetensors"))
    elif path.is_file():
        files = [path]
    else:
        raise ValueError(f"{path} does not exist")

    weights = {}
    for file in files:
        with safetensors.safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if selected(key):
                    weights[key] = f.get_tensor(key)
    return weights


def broadcast_weights(weights, cpu_offload):
    """Replicate rank 0 weights on each rank's local device or in CPU memory."""
    from lightx2v.utils.ggml_tensor import GGMLTensor

    source = dist.get_rank() == 0
    metadata = [None]
    if source:
        # Mixed GGUF tensors need their logical shape and format as well as the packed byte layout.
        layout = {}
        for key, weight in weights.items():
            if not isinstance(weight, (torch.Tensor, GGMLTensor)):
                layout = f"Expected tensor for {key}, got {type(weight).__name__}"
                break
            if weight.device.type == "meta":
                layout = f"Cannot broadcast meta tensor for {key}"
                break
            ggml = (weight.orig_shape, weight.gguf_type) if isinstance(weight, GGMLTensor) else None
            layout[key] = (weight.shape, weight.dtype, ggml)
        metadata[0] = layout
    dist.broadcast_object_list(metadata, src=0)
    if isinstance(metadata[0], str):
        raise TypeError(metadata[0])

    result = {}
    for key, (shape, dtype, ggml) in metadata[0].items():
        tensor = torch.empty(shape, dtype=dtype, device=AI_DEVICE)
        if source:
            weight = weights[key]
            tensor.copy_(weight.data if ggml else weight, non_blocking=True)
        dist.broadcast(tensor, src=0)
        if cpu_offload:
            # Finish the device-to-host copy before releasing the staging buffer.
            tensor = tensor.cpu()
        result[key] = GGMLTensor(tensor, *ggml) if ggml else tensor

    if cpu_offload:
        torch_device_module.empty_cache()
    logger.info(f"Weights distributed across {dist.get_world_size()} devices on {'cpu' if cpu_offload else AI_DEVICE}")
    return result


def load_weights(checkpoint_path, cpu_offload=False, remove_key=None, load_from_rank0=False, include_keys=None):
    if not load_from_rank0 or not dist.is_initialized():
        return _read_weights(checkpoint_path, remove_key, include_keys)
    with sync_rank_errors("Checkpoint loading"):
        weights = _read_weights(checkpoint_path, remove_key, include_keys) if dist.get_rank() == 0 else None
    return broadcast_weights(weights, cpu_offload)


def best_output_size(w, h, dw, dh, expected_area):
    # float output size
    ratio = w / h
    ow = (expected_area * ratio) ** 0.5
    oh = expected_area / ow

    # process width first
    ow1 = int(ow // dw * dw)
    oh1 = int(expected_area / ow1 // dh * dh)
    assert ow1 % dw == 0 and oh1 % dh == 0 and ow1 * oh1 <= expected_area
    ratio1 = ow1 / oh1

    # process height first
    oh2 = int(oh // dh * dh)
    ow2 = int(expected_area / oh2 // dw * dw)
    assert oh2 % dh == 0 and ow2 % dw == 0 and ow2 * oh2 <= expected_area
    ratio2 = ow2 / oh2

    # compare ratios
    if max(ratio / ratio1, ratio1 / ratio) < max(ratio / ratio2, ratio2 / ratio):
        return ow1, oh1
    else:
        return ow2, oh2


def get_crop_bbox(ori_h, ori_w, tgt_h, tgt_w):
    tgt_ar = tgt_h / tgt_w
    ori_ar = ori_h / ori_w
    if abs(ori_ar - tgt_ar) < 0.01:
        return 0, ori_h, 0, ori_w
    if ori_ar > tgt_ar:
        crop_h = max(1, int(tgt_ar * ori_w))
        y0 = (ori_h - crop_h) // 2
        y1 = y0 + crop_h
        return y0, y1, 0, ori_w
    else:
        crop_w = max(1, int(ori_h / tgt_ar))
        x0 = (ori_w - crop_w) // 2
        x1 = x0 + crop_w
        return 0, ori_h, x0, x1


def isotropic_crop_resize(frames: torch.Tensor, size: tuple):
    """
    frames: (C, H, W) or (T, C, H, W) or (N, C, H, W)
    size: (H, W)
    """
    h, w = size
    y0, y1, x0, x1 = get_crop_bbox(*frames.shape[-2:], h, w)
    return resize(frames[..., y0:y1, x0:x1], [h, w], InterpolationMode.BICUBIC, antialias=True)


def fixed_shape_resize(img, target_height, target_width):
    orig_height, orig_width = img.shape[-2:]

    target_ratio = target_height / target_width
    orig_ratio = orig_height / orig_width

    if orig_ratio > target_ratio:
        crop_width = orig_width
        crop_height = int(crop_width * target_ratio)
    else:
        crop_height = orig_height
        crop_width = int(crop_height / target_ratio)

    cropped_img = TF.center_crop(img, [crop_height, crop_width])

    resized_img = TF.resize(cropped_img, [target_height, target_width], antialias=True)

    h, w = resized_img.shape[-2:]
    return resized_img, h, w


def get_rank_and_world_size():
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1
