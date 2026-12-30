# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Single-person SAM2 tracking and mask expansion for Wan Animate replacement."""

import cv2
import numpy as np
from PIL import Image
from loguru import logger
from torchvision.transforms.functional import normalize, to_tensor

from tools.preprocess.wan_animate.vitpose import valid_body_points

CHUNK_SIZE = 400
PROMPT_JOINTS = [0, 1, 2, 5, 8, 11, 10, 13]  # Nose, neck, shoulders, hips and ankles


class _SamFrames:
    """Prepare one frame when SAM2 requests it, keeping the sampled RGB video on the CPU."""

    def __init__(self, frames, image_size):
        self.frames = frames
        self.size = (image_size, image_size)

    def __getitem__(self, index):
        image = Image.fromarray(self.frames[index]).resize(self.size)
        return normalize(to_tensor(image), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def _track(predictor, frames, prompts):
    # SAM2's init_state expects encoded video or a directory. Reuse the exact ViTPose frames.
    height, width = frames[0].shape[:2]
    state = {
        "images": _SamFrames(frames, predictor.image_size),
        "num_frames": len(frames),
        "video_height": height,
        "video_width": width,
        "device": predictor.device,
        "storage_device": predictor.device,
        "offload_video_to_cpu": True,
        "offload_state_to_cpu": False,
        "point_inputs_per_obj": {},
        "mask_inputs_per_obj": {},
        "cached_features": {},
        "constants": {},
        "obj_id_to_idx": {},
        "obj_idx_to_id": {},
        "obj_ids": [],
        "output_dict_per_obj": {},
        "temp_output_dict_per_obj": {},
        "frames_tracked_per_obj": {},
    }
    for index, points in prompts.items():
        predictor.add_new_points_or_box(state, index, obj_id=1, points=points, labels=np.ones(len(points), dtype=np.int32))
    yield from predictor.propagate_in_video(state)


def _body_prompts(poses, valid):
    prompts = {}
    for index, pose in enumerate(poses):
        if not valid[index]:
            continue
        body = pose["keypoints_body"][PROMPT_JOINTS]
        points = body[valid_body_points(body), :2]
        if len(points):
            prompts[index] = (points * (pose["width"], pose["height"])).astype(np.int32)

    count = 4 if len(poses) > 4 else 1
    step = len(poses) // count
    selected = [i for i in range(0, count * step, step) if i in prompts]
    if selected:
        # SAM2 tracks forward from the first prompt. Keep the earliest usable frame.
        first = next(iter(prompts))
        if first < selected[0]:
            selected.insert(0, first)
    elif len(prompts) > count:
        indices = list(prompts)
        selected = [indices[i] for i in np.linspace(0, len(indices) - 1, count, dtype=np.int32)]
    else:
        return prompts
    return {i: prompts[i] for i in selected}


def expand_mask(mask, kernel, iterations, w_len, h_len):
    """Dilate a binary mask and fill each occupied cell of the Wan foreground grid."""
    result = cv2.dilate(mask, kernel, iterations=iterations)
    x, y, width, height = cv2.boundingRect(result)
    # Wan leaves the last row and column of the bounding box at their dilated values.
    right, bottom = x + width - 1, y + height - 1
    dx = max(1, (width - 1) // w_len)
    dy = max(1, (height - 1) // h_len)
    for top in range(y, bottom, dy):
        for left in range(x, right, dx):
            cell = result[top : min(top + dy, bottom), left : min(left + dx, right)]
            if cell.any():
                cell[:] = 1
    return result


def replacement_masks(predictor, frames, poses, valid, iterations, k, w_len, h_len):
    """Keep zero masks for invalid frames and frames preceding each chunk's first prompt."""
    if iterations > 0 and min(k, w_len, h_len) < 1:
        raise ValueError("Mask dilation requires positive k, w_len and h_len")
    masks = np.zeros((len(frames), *frames[0].shape[:2]), dtype=np.uint8)
    kernel = np.ones((k, k), np.uint8) if iterations > 0 else None
    replaced = 0
    for start in range(0, len(frames), CHUNK_SIZE):
        chunk = slice(start, start + CHUNK_SIZE)
        prompts = _body_prompts(poses[chunk], valid[chunk])
        if not prompts:
            continue
        for index, _, logits in _track(predictor, frames[chunk], prompts):
            frame = start + index
            if not valid[frame]:
                continue
            mask = (logits[0, 0] > 0).byte().cpu().numpy()
            if mask.any():
                masks[frame] = expand_mask(mask, kernel, iterations, w_len, h_len) if iterations > 0 else mask
                replaced += 1

    if not replaced:
        raise ValueError("Animate replace preprocessing failed: no stable human body detected in driving video")
    logger.info("Replacing the character in {} of {} frames", replaced, len(frames))
    return masks
