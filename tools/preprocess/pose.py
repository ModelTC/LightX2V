# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""ONNX image models and OpenPose geometry shared by Wan Animate and LTX."""

import math
from pathlib import Path

import cv2
import numpy as np


class OnnxModel:
    """A single-input image model. The caller handles preprocessing and output decoding."""

    def __init__(self, path, device):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing pose checkpoint: {path}")
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise ImportError("Pose detection requires onnxruntime-gpu for CUDA or onnxruntime for CPU.") from error

        backend, _, index = device.partition(":")
        providers = ["CPUExecutionProvider"]
        if backend == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, ("CUDAExecutionProvider", {"device_id": int(index or 0)}))
        self.session = ort.InferenceSession(path, providers=providers)
        self.input = self.session.get_inputs()[0]

    def __call__(self, batch):
        return self.session.run(None, {self.input.name: batch})


def box_center_size(box):
    """Return the center and unpadded dimensions of an xyxy box."""
    x1, y1, x2, y2 = box
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    return center, x2 - x1, y2 - y1


# COCO WholeBody landmarks after the 17 body and 6 foot points.
FACE = slice(23, 91)
LEFT_HAND = slice(91, 112)
RIGHT_HAND = slice(112, 133)


def openpose_body(keypoints):
    """Reorder one person's WholeBody points and insert the shoulder midpoint at index 1."""
    body = keypoints[[0, 5, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]]
    body[1] = (keypoints[5] + keypoints[6]) / 2
    return body


# Parent before child, also used for Wan skeleton reconstruction.
BODY_LIMBS = (
    (1, 2),
    (1, 5),  # Shoulders
    (2, 3),
    (3, 4),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (9, 10),  # Right leg
    (1, 11),
    (11, 12),
    (12, 13),  # Left leg
    (1, 0),
    (0, 14),
    (14, 16),
    (0, 15),
    (15, 17),  # Head
)
BODY_COLORS = (
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
    (170, 0, 255),
    (255, 0, 255),
    (255, 0, 170),
    (255, 0, 85),
)
# Five chains of four joints, each starting at the wrist.
HAND_LIMBS = tuple((i if i % 4 else 0, i + 1) for i in range(20))


def draw_limb(canvas, start, end, color, width):
    """Draw a filled ellipse between two pixel coordinates on the output canvas."""
    x1, y1 = start
    x2, y2 = end
    center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
    length = math.hypot(x1 - x2, y1 - y2)
    angle = math.degrees(math.atan2(y1 - y2, x1 - x2))
    polygon = cv2.ellipse2Poly(center, (int(length / 2), width), int(angle), 0, 360, 1)
    cv2.fillConvexPoly(canvas, polygon, color)


def draw_body(canvas, points, limbs, limb_colors, joint_colors, width):
    """Draw visible limbs first, then joints. Missing points are None."""
    for (a, b), color in zip(limbs, limb_colors):
        if points[a] is not None and points[b] is not None:
            draw_limb(canvas, points[a], points[b], color, width)
    for point, color in zip(points, joint_colors):
        if point is not None:
            cv2.circle(canvas, (int(point[0]), int(point[1])), width, color, thickness=-1)


def draw_hand(canvas, points, colors, width, radius):
    """Draw a hand from integer pixel coordinates or None for missing joints."""
    for (a, b), color in zip(HAND_LIMBS, colors):
        if points[a] is not None and points[b] is not None:
            cv2.line(canvas, points[a], points[b], color, thickness=width)
    for point in points:
        if point is not None:
            cv2.circle(canvas, point, radius, (0, 0, 255), thickness=-1)
