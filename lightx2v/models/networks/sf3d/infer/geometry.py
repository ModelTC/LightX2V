import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float, Int, Num
from torch import Tensor

EPS_DTYPE = {
    torch.float16: 1e-4,
    torch.bfloat16: 1e-4,
    torch.float32: 1e-7,
    torch.float64: 1e-8,
}

ValidScale = tuple[float, float] | Num[Tensor, "2 D"]


def dot(x, y, dim=-1):
    return torch.sum(x * y, dim, keepdim=True)


def normalize(x, dim=-1, eps=None):
    if eps is None:
        eps = EPS_DTYPE[x.dtype]
    return F.normalize(x, dim=dim, p=2, eps=eps)


def scale_tensor(dat: Num[Tensor, "... D"], inp_scale: ValidScale, tgt_scale: ValidScale):
    dat = (dat - inp_scale[0]) / (inp_scale[1] - inp_scale[0])
    dat = dat * (tgt_scale[1] - tgt_scale[0]) + tgt_scale[0]
    return dat


def _fold_3x3(columns, height, width):
    """Sum overlapping 3x3 patches on Ascend without requiring col2im."""
    batch, channels, _ = columns.shape
    patches = columns.reshape(batch, channels // 9, 3, 3, height - 2, width - 2)
    result = columns.new_zeros((batch, channels // 9, height, width))
    for row in range(3):
        for col in range(3):
            result[:, :, row : row + height - 2, col : col + width - 2] += patches[:, :, row, col]
    return result


def dilate_fill(img, mask, iterations=10):
    oldMask = mask.float()
    oldImg = img

    mask_kernel = torch.ones(
        (1, 1, 3, 3),
        dtype=oldMask.dtype,
        device=oldMask.device,
    )

    for i in range(iterations):
        newMask = torch.nn.functional.max_pool2d(oldMask, 3, 1, 1)

        # Fill the extension with mean color of old valid regions
        img_unfold = F.unfold(oldImg, (3, 3)).view(1, 3, 3 * 3, -1)
        mask_unfold = F.unfold(oldMask, (3, 3)).view(1, 1, 3 * 3, -1)
        new_mask_unfold = F.unfold(newMask, (3, 3)).view(1, 1, 3 * 3, -1)

        # Average color of the valid region
        mean_color = (img_unfold.sum(dim=2) / mask_unfold.sum(dim=2).clip(1)).unsqueeze(2)
        # Extend it to the new region
        fill_color = (mean_color * new_mask_unfold).view(1, 3 * 3 * 3, -1)

        mask_conv = F.conv2d(newMask, mask_kernel, padding=1)  # Get the sum for each kernel patch
        height, width = img.shape[-2:]
        if fill_color.device.type == "npu":
            summed = _fold_3x3(fill_color, height, width)
        else:
            summed = F.fold(fill_color, (height, width), (3, 3))
        newImg = summed / mask_conv.clamp(1)

        diffMask = newMask - oldMask

        oldMask = newMask
        oldImg = torch.lerp(oldImg, newImg, diffMask)

    return oldImg


def float32_to_uint8_np(
    x: Float[np.ndarray, "*B H W C"],
    dither: bool = True,
    dither_mask: Float[np.ndarray, "*B H W C"] | None = None,
    dither_strength: float = 1.0,
) -> Int[np.ndarray, "*B H W C"]:
    if dither:
        dither = dither_strength * np.random.rand(*x[..., :1].shape).astype(np.float32) - 0.5
        if dither_mask is not None:
            dither = dither * dither_mask
        return np.clip(np.floor(256.0 * x + dither), 0, 255).astype(np.uint8)
    return np.clip(np.floor(256.0 * x), 0, 255).astype(np.uint8)


def convert_data(data):
    return data.detach().float().cpu().numpy() if data.dtype in (torch.float16, torch.bfloat16) else data.detach().cpu().numpy()
