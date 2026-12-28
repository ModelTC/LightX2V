# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""RGB sampling, letterboxing and silent condition videos for Wan Animate and LTX."""

import math
from contextlib import contextmanager

import av
import cv2
import numpy as np

from lightx2v.utils.video_io import atomic_video_output, get_video_metadata


def get_frame_indices(frame_count, source_fps, count, target_fps):
    """Select the nearest source frame at each output time, repeating the last if needed."""
    times = np.arange(count) / target_fps
    return np.minimum(np.round(times * source_fps).astype(int), frame_count - 1)


class VideoSampler:
    """Read video metadata once and sample at the requested rate in presentation order."""

    def __init__(self, path, fps):
        self.path = path
        self.source_fps, self.source_count, _, _ = get_video_metadata(path)
        if not self.source_count:
            raise ValueError(f"No video frames in {path}")
        self.fps = self.source_fps if fps == -1 else fps
        if self.fps <= 0:
            raise ValueError("Expected positive FPS or -1 to keep the source frame rate")
        self.num_frames = self.source_count if self.fps == self.source_fps else int(self.source_count * self.fps / self.source_fps)

    def frames(self, count):
        """Yield RGB frames in order. Repeated indices share an array, so callers must not mutate it."""
        if count < 1:
            raise ValueError(f"Video is too short to sample at {self.fps} FPS: {self.path}")
        indices = get_frame_indices(self.source_count, self.source_fps, count, self.fps)
        pos = 0
        with av.open(self.path) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index != indices[pos]:
                    continue
                rgb = frame.to_ndarray(format="rgb24")
                rotation = frame.rotation
                if rotation and rotation % 90 == 0:
                    # Keep the rotated layout compatible with OpenCV drawing canvases.
                    rgb = np.ascontiguousarray(np.rot90(rgb, rotation // 90))
                while indices[pos] == index:
                    yield rgb
                    pos += 1
                    if pos == count:
                        return
        raise ValueError(f"Video ended after {pos} of {count} requested frames: {self.path}")


def read_image(path):
    """Read a reference image in the same RGB format as the sampled video."""
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    return image[..., ::-1]


def calculate_new_size(orig_w, orig_h, target_area, divisor):
    """Preserve the aspect ratio and round each side down to the model's stride."""
    height = math.sqrt(target_area / (orig_w / orig_h))
    width = target_area / height
    return int(width // divisor) * divisor, int(height // divisor) * divisor


def padding_resize(image, height, width, interpolation=None):
    """Fit RGB pixels inside a black canvas, putting odd padding on the right or bottom."""
    h, w = image.shape[:2]
    if interpolation is None:
        interpolation = cv2.INTER_AREA if width * height < w * h else cv2.INTER_LINEAR
    if h / w > height / width:
        new_h, new_w = height, int(height / h * w)
    else:
        new_h, new_w = int(width / w * h), width
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    dy, dx = height - new_h, width - new_w
    if not (dy or dx):
        return resized
    return cv2.copyMakeBorder(resized, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_CONSTANT)


def resize_by_area(image, target_area, divisor):
    h, w = image.shape[:2]
    new_w, new_h = calculate_new_size(w, h, target_area, divisor)
    return padding_resize(image, new_h, new_w)


@contextmanager
def video_output(path, frame_count):
    """Publish the MP4 only after its frame count matches the requested length."""
    with atomic_video_output(path) as output:
        yield output
        _, written, _, _ = get_video_metadata(output)
        if written != frame_count:
            raise RuntimeError(f"Encoded {written} of {frame_count} frames for {path}")
