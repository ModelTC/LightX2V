# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""LTX control frames with YOLOX and DWPose (https://huggingface.co/yzd-v/DWPose).

Reference: https://github.com/IDEA-Research/DWPose/tree/onnx/ControlNet-v1-1-nightly/annotator/dwpose
"""

import math

import cv2
import numpy as np

from tools.preprocess.pose import BODY_COLORS, BODY_LIMBS, FACE, LEFT_HAND, RIGHT_HAND, OnnxModel, box_center_size, draw_body, draw_hand, openpose_body

HAND_COLORS = BODY_COLORS + BODY_COLORS[:2]


def _yolox_grid(height, width):
    grids, strides = [], []
    for stride in (8, 16, 32):
        y, x = np.indices((height // stride, width // stride))
        grid = np.column_stack((x.ravel(), y.ravel()))
        grids.append(grid)
        strides.append(np.full((len(grid), 1), stride))
    return np.concatenate(grids), np.concatenate(strides)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[np.intp]:
    """YOLOX counts both endpoints when computing areas and intersections."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-12)
        order = order[1:][iou <= iou_thr]
    return keep


def _person_boxes(output, grid, strides, ratio):
    """Keep only the COCO person class before class-specific NMS."""
    scores = output[:, 4] * output[:, 5]
    keep = scores > 0.3
    candidates = output[keep, :4]
    centers = ((candidates[:, :2] + grid[keep]) * strides[keep]).astype(np.float32)
    size = (np.exp(candidates[:, 2:]) * strides[keep]).astype(np.float32)
    boxes = np.column_stack((centers - size / 2, centers + size / 2)) / ratio
    return boxes[_nms(boxes, scores[keep], iou_thr=0.45)]


class YOLOX:
    def __init__(self, path, device):
        self.model = OnnxModel(path, device)
        self.height, self.width = self.model.input.shape[2:]
        self.grid, self.strides = _yolox_grid(self.height, self.width)

    def __call__(self, image):
        # YOLOX anchors the resized BGR frame at the top left and pads with gray.
        h, w = image.shape[:2]
        ratio = min(self.height / h, self.width / w)
        rh, rw = int(h * ratio), int(w * ratio)
        padded = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        padded[:rh, :rw] = cv2.resize(image, (rw, rh))
        batch = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        output = self.model(batch)[0][0]
        return _person_boxes(output, self.grid, self.strides, ratio)


def pose_warp(box, width, height, rotation=0):
    """Affine transform from a padded person box to the DWPose input canvas."""
    center, w, h = box_center_size(box)
    crop_width = max(w * 1.25, h * 1.25 * (width / height))
    angle = math.radians(rotation)
    direction = np.array([math.sin(angle), -math.cos(angle)], dtype=np.float32) * (crop_width / 2)
    top = center + direction
    src = np.array([center, top, top + (-direction[1], direction[0])], dtype=np.float32)
    top_y = (height - width) / 2
    dst = np.array([(width / 2, height / 2), (width / 2, top_y), (width, top_y)], dtype=np.float32)
    return cv2.getAffineTransform(src, dst)


def _simcc_decode(simcc_x, simcc_y):
    """Decode the two axis distributions at two bins per pixel."""
    points = np.stack((simcc_x.argmax(axis=2), simcc_y.argmax(axis=2)), axis=-1).astype(np.float32) / 2
    scores = np.minimum(simcc_x.max(axis=2), simcc_y.max(axis=2))
    points[scores <= 0] = -1
    return points, scores


def estimate_pose(model, image, boxes):
    """Return WholeBody pixel coordinates and confidence scores for each person."""
    if not len(boxes):
        return np.empty((0, 133, 2), dtype=np.float32), np.empty((0, 133), dtype=np.float32)

    batch_size, _, height, width = model.input.shape
    warps = [pose_warp(box, width, height) for box in boxes]
    crops = [cv2.warpAffine(image, warp, (width, height)) for warp in warps]
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    batch = (np.stack(crops) - mean) / std
    batch = np.ascontiguousarray(batch.transpose(0, 3, 1, 2))

    if batch_size == 1 and len(batch) > 1:
        # Some ONNX exports accept only one person per inference.
        outputs = [model(crop[None]) for crop in batch]
        simcc_x = np.concatenate([out[0] for out in outputs])
        simcc_y = np.concatenate([out[1] for out in outputs])
    else:
        simcc_x, simcc_y = model(batch)
    points, scores = _simcc_decode(simcc_x, simcc_y)
    keypoints = np.empty_like(points)
    for i, (warp, person) in enumerate(zip(warps, points, strict=True)):
        inverse = cv2.invertAffineTransform(warp)
        homogeneous = np.column_stack((person, np.ones(len(person), dtype=np.float32)))
        keypoints[i] = homogeneous @ inverse.T
    return keypoints, scores


def draw_person(canvas, keypoints, include_hands, include_face):
    body = openpose_body(keypoints)
    # DWPose requires both shoulders above the threshold to draw the neck.
    shoulder_score = min(body[2, 2], body[5, 2])
    body[1, 2] = shoulder_score if shoulder_score > 0.3 else 0
    points = [(x, y) if score >= 0.3 and x >= 0 and y >= 0 else None for x, y, score in body]
    draw_body(canvas, points, BODY_LIMBS, BODY_COLORS, BODY_COLORS, width=4)

    if include_hands:
        for hand in (keypoints[LEFT_HAND], keypoints[RIGHT_HAND]):
            points = [(int(x), int(y)) if score >= 0.3 and x >= 0 and y >= 0 else None for x, y, score in hand]
            draw_hand(canvas, points, HAND_COLORS, width=2, radius=3)
    if include_face:
        for x, y, score in keypoints[FACE]:
            if score >= 0.5 and x >= 0 and y >= 0:
                cv2.circle(canvas, (int(x), int(y)), 2, (255, 255, 255), thickness=-1)


class DWPose:
    def __init__(self, detector_path, pose_path, device):
        self.detector = YOLOX(detector_path, device)
        self.model = OnnxModel(pose_path, device)

    def detect(self, frame):
        image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        boxes = self.detector(image)
        return estimate_pose(self.model, image, boxes)

    def __call__(self, frame, include_hands=False, include_face=False):
        """Render all detected people on the black LTX control canvas."""
        keypoints, scores = self.detect(frame)
        canvas = np.zeros_like(frame)
        for person, confidence in zip(keypoints, scores, strict=True):
            draw_person(canvas, np.column_stack((person, confidence)), include_hands, include_face)
        return canvas
