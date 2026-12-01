from dataclasses import dataclass
from math import isqrt

import numpy as np
import torch.nn.functional as F
from loguru import logger

from lightx2v.models.networks.minimax_h3.packing import CANVAS_MULTIPLE, MAX_PIXELS
from lightx2v.utils.utils import resize_resampling_frames
from lightx2v_platform.base.global_var import AI_DEVICE


def _fit_size(height, width, scale):
    return max(2, round(height * scale / 2) * 2), max(2, round(width * scale / 2) * 2)


@dataclass(frozen=True)
class HeadSwapCanvas:
    """Fit the guide in the adapter's square canvas and export the requested rectangle."""

    height: int
    width: int
    edge: int
    content_height: int
    content_width: int

    @classmethod
    def from_source(cls, source_height, source_width, size):
        if size:
            height, width = size
            if min(height, width) < 2 or height % 2 or width % 2:
                raise ValueError("BFS H3 output size must contain positive even dimensions [height, width]")
        else:
            height, width = _fit_size(source_height, source_width, min(1.0, 768 / max(source_height, source_width)))
        requested_edge = (max(height, width) + CANVAS_MULTIPLE - 1) // CANVAS_MULTIPLE * CANVAS_MULTIPLE
        max_edge = isqrt(MAX_PIXELS) // CANVAS_MULTIPLE * CANVAS_MULTIPLE
        edge = min(requested_edge, max_edge)
        if edge < requested_edge:
            logger.info("BFS H3 renders on a {}x{} canvas within H3's {} pixel budget and resizes the crop to {}x{}", edge, edge, MAX_PIXELS, width, height)
        content_height, content_width = _fit_size(height, width, min(1.0, edge / max(height, width)))
        return cls(height, width, edge, content_height, content_width)

    def fit_guide(self, frames):
        source_h, source_w = frames.shape[1:3]
        scale = min(self.content_height / source_h, self.content_width / source_w)
        height, width = _fit_size(source_h, source_w, scale)
        resized = resize_resampling_frames(frames, height, width, device=AI_DEVICE)
        if height == width == self.edge:
            return resized
        top, left = (self.edge - height) // 2, (self.edge - width) // 2
        padded = np.zeros((len(frames), self.edge, self.edge, 3), dtype=np.uint8)
        padded[:, top : top + height, left : left + width] = resized
        return padded

    def crop_output(self, video):
        top, left = (self.edge - self.content_height) // 2, (self.edge - self.content_width) // 2
        video = video[..., top : top + self.content_height, left : left + self.content_width]
        if video.shape[-2:] == (self.height, self.width):
            return video
        # Decode returns [1,C,F,H,W]; bilinear interpolation only resizes space.
        frames = video[0].transpose(0, 1)
        return F.interpolate(frames, size=(self.height, self.width), mode="bilinear", align_corners=False).transpose(0, 1).unsqueeze(0)
