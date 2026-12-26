import cv2
import numpy as np
from PIL import Image


def check_size(width, height):
    if width % 16 or height % 16 or min(width, height) < 256 or max(width, height) > 8192 or width * height > 4096**2 or max(width, height) > 6 * min(width, height):
        raise ValueError(f"Unsupported Ideogram size {width}x{height}. Use multiples of 16 in [256, 8192], at most 4096² pixels and at most 6:1 aspect ratio.")


def reference_sizes(images):
    sizes = []
    for image in images:
        scale = min(1.0, 4096 / (image.width * image.height) ** 0.5)
        width, height = (int(side * scale) // 32 * 32 for side in image.size)
        check_size(width, height)
        sizes.append((width, height))
    if sum(w * h // 32**2 for w, h in sizes) > 20480:
        raise ValueError("Reference images exceed the combined budget of 20480 tokens")
    return sizes


# Adapted from ideogram-oss/ideogram4.6, src/ideogram4/snapback.py (Apache-2.0).
def snapback(image, reference):
    """Restore unchanged pixels using Ideogram's feathered difference mask and Lab shade matching."""
    out = np.asarray(image, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    difference = cv2.GaussianBlur(np.abs(out - ref).mean(axis=-1), (0, 0), 8)
    core = (difference >= 15).astype(np.uint8)
    if not core.any():
        return reference
    distance = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    alpha = np.clip(1 - distance / 60, 0, 1)
    alpha = (alpha**2 * (3 - 2 * alpha))[..., None]

    ring = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121))) > core
    if ring.sum() > 50:
        lab = cv2.cvtColor(out / 255, cv2.COLOR_RGB2LAB)
        target = cv2.cvtColor(ref / 255, cv2.COLOR_RGB2LAB)
        for channel in range(3):
            lab[..., channel] += target[..., channel][ring].mean() - lab[..., channel][ring].mean()
        out = (cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).clip(0, 1) * 255).round()
    return Image.fromarray((ref * (1 - alpha) + out * alpha).clip(0, 255).astype(np.uint8))
