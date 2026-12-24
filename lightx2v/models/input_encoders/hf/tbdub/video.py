"""TBDub's cropped-video input and student continuation layout (25 FPS)."""

import cv2
import numpy as np
import torch
from PIL import Image


def read_video(path, size, fps=25, frame_limit=None):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(source_fps) or abs(source_fps - fps) > 0.01:
            raise ValueError(f"TBDub requires a readable {fps}-FPS cropped video; got {source_fps:g} FPS: {path}")
        while frame_limit is None or len(frames) < frame_limit:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != tuple(size):
                rgb = np.asarray(Image.fromarray(rgb).resize((size[1], size[0]), Image.Resampling.BILINEAR))
            frames.append(rgb)
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    return np.stack(frames)


def continuation_frames(frames, count, motion_frames=5):
    """Ping-pong a short reference and prepend the student's first-frame history."""
    if len(frames) == 1:
        indices = np.zeros(count, dtype=np.int64)
    else:
        period = 2 * (len(frames) - 1)
        indices = np.arange(count) % period
        indices = np.minimum(indices, period - indices)
    reference = frames[indices]
    return np.concatenate((np.repeat(reference[:1], motion_frames, axis=0), reference)), reference


def video_tensor(frames, device, dtype):
    # The source casts pixels before normalization; normalizing in FP32 first
    # produces different BF16 VAE inputs.
    pixels = torch.from_numpy(np.ascontiguousarray(frames)).to(device=device, dtype=dtype)
    return (pixels * (2.0 / 255.0) - 1).permute(3, 0, 1, 2).contiguous()


def match_reference_colors(frames, reference):
    """Per-frame Lab matching used by the released cropped-video inference."""
    from skimage.color import lab2rgb, rgb2lab

    output = []
    for frame, source in zip(frames, reference, strict=True):
        generated_lab = rgb2lab(frame / 255.0)
        source_lab = rgb2lab(source / 255.0)
        corrected = generated_lab.copy()
        # Preserve source reduction order. Multi-axis reductions accumulate
        # differently on constant frames and can change the zero-std branch.
        for channel in range(3):
            mean = generated_lab[:, :, channel].mean()
            std = generated_lab[:, :, channel].std()
            reference_mean = source_lab[:, :, channel].mean()
            reference_std = source_lab[:, :, channel].std()
            if std == 0:
                corrected[:, :, channel] = reference_mean
            else:
                corrected[:, :, channel] = (corrected[:, :, channel] - mean) * (reference_std / std) + reference_mean
        output.append((lab2rgb(corrected).clip(0, 1) * 255).astype(np.uint8))
    return np.stack(output)


def _rgb_to_lab(rgb):
    rgb = rgb.float() / 255
    r, g, b = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055).pow(2.4), rgb / 12.92).unbind(-1)
    # sRGB, D65 illuminant and 2-degree observer, as in skimage.rgb2lab.
    x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.95047
    y = 0.212671 * r + 0.715160 * g + 0.072169 * b
    z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.08883
    xyz = torch.stack((x, y, z), dim=-1)
    x, y, z = torch.where(xyz > 0.008856, xyz.pow(1 / 3), 7.787 * xyz + 16 / 116).unbind(-1)
    return torch.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), dim=-1)


@torch.compile(fullgraph=True, dynamic=True)
def match_reference_colors_gpu(frames, reference):
    """Fuse pixel transforms and per-frame Lab statistics on the decoding GPU."""
    generated = _rgb_to_lab(frames)
    generated_var, generated_mean = torch.var_mean(generated, dim=(1, 2), correction=0, keepdim=True)
    ref_var, ref_mean = torch.var_mean(_rgb_to_lab(reference), dim=(1, 2), correction=0, keepdim=True)
    gain = torch.where(generated_var > 0, (ref_var / generated_var).sqrt(), 0)
    lightness, a, b = ((generated - generated_mean) * gain + ref_mean).unbind(-1)
    y = (lightness + 16) / 116
    xyz = torch.stack((a / 500 + y, y, (y - b / 200).clamp_min(0)), dim=-1)
    x, y, z = torch.where(xyz > 0.2068966, xyz.pow(3), (xyz - 16 / 116) / 7.787).unbind(-1)
    x, z = x * 0.95047, z * 1.08883
    rgb = torch.stack(
        (
            3.24048134 * x - 1.53715152 * y - 0.49853633 * z,
            -0.96925495 * x + 1.87599 * y + 0.04155593 * z,
            0.05564664 * x - 0.20404134 * y + 1.05731107 * z,
        ),
        dim=-1,
    )
    rgb = torch.where(rgb > 0.0031308, 1.055 * rgb.clamp_min(0).pow(1 / 2.4) - 0.055, 12.92 * rgb)
    return (rgb.clamp(0, 1) * 255).to(torch.uint8)
