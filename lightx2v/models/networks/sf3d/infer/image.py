import numpy as np
import rembg
import torch
import torchvision.transforms.functional as torchvision_F
from PIL import Image
from sf3d.utils import get_1d_bounds

from lightx2v_platform.ops.sf3d import MLU_FAST


def create_intrinsic_from_fov_deg(fov_deg: float, cond_height: int, cond_width: int):
    intrinsic = get_intrinsic_from_fov(
        np.deg2rad(fov_deg),
        H=cond_height,
        W=cond_width,
    )
    intrinsic_normed_cond = intrinsic.clone()
    intrinsic_normed_cond[..., 0, 2] /= cond_width
    intrinsic_normed_cond[..., 1, 2] /= cond_height
    intrinsic_normed_cond[..., 0, 0] /= cond_width
    intrinsic_normed_cond[..., 1, 1] /= cond_height

    return intrinsic, intrinsic_normed_cond


def remove_background(image, rembg_session):
    if image.getextrema()[3][0] < 255:
        return image
    return rembg.remove(image, session=rembg_session)


def get_bbox_from_mask(mask, thr=0.5):
    masks_for_box = (mask > thr).astype(np.float32)
    if not masks_for_box.any():
        raise ValueError("SF3D requires a visible foreground")
    x0, x1 = get_1d_bounds(masks_for_box.sum(axis=-2))
    y0, y1 = get_1d_bounds(masks_for_box.sum(axis=-1))
    return x0, y0, x1, y1


def resize_foreground(
    image: Image.Image | np.ndarray,
    ratio: float,
) -> Image:
    # Get bounding box
    mask_np = np.array(image)[:, :, -1]
    x1, y1, x2, y2 = get_bbox_from_mask(mask_np, thr=0.5)
    h, w = y2 - y1, x2 - x1
    yc, xc = (y1 + y2) / 2, (x1 + x2) / 2
    scale = max(h, w) / ratio

    new_image = torchvision_F.crop(
        image,
        top=int(yc - scale / 2),
        left=int(xc - scale / 2),
        height=int(scale),
        width=int(scale),
    )

    return new_image


def get_intrinsic_from_fov(fov, H, W):
    focal_length = 0.5 * H / np.tan(0.5 * fov)
    intrinsic = np.identity(3, dtype=np.float32)
    intrinsic[0, 0] = focal_length
    intrinsic[1, 1] = focal_length
    intrinsic[0, 2] = W / 2.0
    intrinsic[1, 2] = H / 2.0

    return torch.from_numpy(intrinsic)


def resize_condition(image, size):
    """Resize a batched channel-last tensor and add its single camera view."""
    if MLU_FAST and image.device.type == "mlu" and image.shape[1:3] == (size, size):
        # Avoid antialiased resize's CPU fallback when the input already fits.
        return image[:, None]
    return torch.nn.functional.interpolate(image.permute(0, 3, 1, 2), (size, size), mode="bilinear", align_corners=False, antialias=True).permute(0, 2, 3, 1)[:, None]
