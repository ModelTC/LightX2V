# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Wan Animate single-person detection, ViTPose decoding and rendering."""

from colorsys import hsv_to_rgb

import cv2
import numpy as np

from tools.preprocess.pose import BODY_COLORS, BODY_LIMBS, FACE, HAND_LIMBS, LEFT_HAND, RIGHT_HAND, OnnxModel, box_center_size, draw_body, draw_hand, openpose_body

DETECTOR_SIZE = 640
POSE_SIZE = (256, 192)
WAN_LIMBS = BODY_LIMBS + ((13, 18), (10, 19))  # Left and right toes
JOINT_COLORS = BODY_COLORS + ((200, 200, 0), (100, 100, 0))
LIMB_COLORS = [tuple(int(c * 0.6) for c in color) for color in JOINT_COLORS]
HAND_COLORS = [tuple(c * 255 for c in hsv_to_rgb(i / len(HAND_LIMBS), 1, 1)) for i in range(len(HAND_LIMBS))]


def select_person(output, image_shape):
    """Decode one YOLOv10 frame and return the chosen person's xyxy box."""
    height, width = image_shape
    scale = np.array([width, height]) / DETECTOR_SIZE
    if output.shape[-1] == 6:
        # End-to-end export: xyxy, confidence, class. Round scaled corners before subtracting.
        corners = (output[:, :4] * np.tile(scale, 2)).astype(output.dtype)
        boxes = np.column_stack((corners[:, :2], corners[:, 2:] - corners[:, :2]))
        scores, classes = output[:, 4], output[:, 5]
    else:
        # Raw COCO exports store center, size and 80 class scores in either axis order.
        if output.shape[0] == 84:
            output = output.T
        size = output[:, 2:4]
        boxes = np.column_stack(((output[:, :2] - size / 2) * scale, size * scale))
        scores = output[:, 4:].max(axis=1)
        classes = output[:, 4:].argmax(axis=1)

    # Wan applies NMS across all classes before selecting the largest plausible person.
    boxes = boxes.astype(np.int32).tolist()
    keep = cv2.dnn.NMSBoxes(boxes, scores.tolist(), score_threshold=0.05, nms_threshold=0.5)
    people = [boxes[i] for i in keep if classes[i] == 0]
    if not people:
        return None

    # The long-side cutoff follows the current winner in NMS order.
    longest = max(max(w, h) for _, _, w, h in people)
    best_area = -1
    best_box = None
    for x, y, w, h in people:
        if w * h > best_area and max(w, h) >= longest * 0.4:
            best_box = (x, y, x + w, y + h)
            best_area = w * h
            longest = max(w, h)
    return best_box


def detect_person(detector, frame):
    resized = cv2.resize(frame, (DETECTOR_SIZE, DETECTOR_SIZE))
    image = (resized / 255.0).transpose(2, 0, 1).astype(np.float32)
    output = detector(image[None])[0][0]
    return select_person(output, frame.shape[:2])


def get_keypoint_bbox(keypoints, scores, threshold=0.5):
    """Return the xyxy bounds of high-confidence joints in the input coordinate system."""
    visible = keypoints[scores > threshold]
    if not len(visible):
        return 0, 0, 0, 0
    x0, y0 = visible.min(axis=0)
    x1, y1 = visible.max(axis=0)
    return x0, y0, x1, y1


def transform_preds(coords, center, scale, output_size):
    """Map (x, y) predictions from the crop to the original image in pixels."""
    scale_x = scale[0] / output_size[0]
    scale_y = scale[1] / output_size[1]
    target_coords = np.empty((len(coords), 2), dtype=coords.dtype)
    target_coords[:, 0] = coords[:, 0] * scale_x + center[0] - scale[0] * 0.5
    target_coords[:, 1] = coords[:, 1] * scale_y + center[1] - scale[1] * 0.5
    return target_coords


def _get_max_preds(heatmaps):
    """Extract peak coordinates and scores from [batch, joints, height, width] heatmaps."""
    batch, joints, _, width = heatmaps.shape
    flat = heatmaps.reshape(batch, joints, -1)
    indices = flat.argmax(axis=2)
    scores = flat.max(axis=2, keepdims=True)
    coords = np.stack((indices % width, indices // width), axis=-1).astype(np.float32)
    return np.where(scores > 0, coords, -1), scores


def _taylor(heatmap, coord):
    """Refine a heatmap peak using its local gradient and Hessian."""
    H, W = heatmap.shape[:2]
    px, py = int(coord[0]), int(coord[1])
    if 1 < px < W - 2 and 1 < py < H - 2:
        dx = 0.5 * (heatmap[py][px + 1] - heatmap[py][px - 1])
        dy = 0.5 * (heatmap[py + 1][px] - heatmap[py - 1][px])
        dxx = 0.25 * (heatmap[py][px + 2] - 2 * heatmap[py][px] + heatmap[py][px - 2])
        dxy = 0.25 * (heatmap[py + 1][px + 1] - heatmap[py - 1][px + 1] - heatmap[py + 1][px - 1] + heatmap[py - 1][px - 1])
        dyy = 0.25 * (heatmap[py + 2][px] - 2 * heatmap[py][px] + heatmap[py - 2][px])
        derivative = np.array([[dx], [dy]])
        hessian = np.array([[dxx, dxy], [dxy, dyy]])
        if dxx * dyy - dxy**2 != 0:
            offset = -np.linalg.inv(hessian) @ derivative
            return coord + offset.ravel()
    return coord


def _gaussian_blur(heatmaps, kernel):
    """Blur each joint with zero padding and preserve its original peak value."""
    border = kernel // 2
    height, width = heatmaps.shape[-2:]
    blurred = np.empty_like(heatmaps)
    for source, target in zip(heatmaps, blurred):
        for heatmap, result in zip(source, target):
            padded = np.zeros((height + 2 * border, width + 2 * border), dtype=np.float32)
            padded[border : border + height, border : border + width] = heatmap
            filtered = cv2.GaussianBlur(padded, (kernel, kernel), 0)
            result[:] = filtered[border : border + height, border : border + width]
            peak = result.max()
            if peak != 0:
                result *= heatmap.max() / peak
    return blurred


def keypoints_from_regression(regression_preds, center, scale, img_size):
    """Map normalized regression predictions to source pixels with unit confidence."""
    preds = regression_preds * img_size
    for i in range(len(preds)):
        preds[i] = transform_preds(preds[i], center[i], scale[i], img_size)
    return preds, np.ones((*preds.shape[:2], 1), dtype=np.float32)


def keypoints_from_heatmaps(heatmaps, center, scale, kernel=11):
    """Decode ViTPose heatmaps with unbiased Taylor refinement in log space."""
    preds, scores = _get_max_preds(heatmaps)
    blurred = _gaussian_blur(heatmaps, kernel)
    log_heatmaps = np.log(np.maximum(blurred, 1e-10))
    height, width = heatmaps.shape[-2:]
    for i, sample in enumerate(log_heatmaps):
        for j, heatmap in enumerate(sample):
            preds[i, j] = _taylor(heatmap, preds[i, j])
        preds[i] = transform_preds(preds[i], center[i], scale[i], (width, height))
    return preds, scores


def get_transform(center, scale, res, rot=0):
    """Build the image-to-crop transform in ViTPose's 200-pixel scale units."""
    height, width = res
    crop_h = 200 * scale
    crop_w = crop_h / (height / width)
    matrix = np.array(
        [
            [width / crop_w, 0, width * (-center[0] / crop_w + 0.5)],
            [0, height / crop_h, height * (-center[1] / crop_h + 0.5)],
            [0, 0, 1],
        ]
    )
    if rot:
        rotation = cv2.getRotationMatrix2D((width / 2, height / 2), rot, 1)
        matrix[:2] = rotation @ matrix
    return matrix


def crop(image, center, scale, res):
    """Round both crop corners before resizing. Pixels outside the image stay black."""
    height, width = res
    inverse = np.linalg.inv(get_transform(center, max(scale), res))
    x0, y0 = np.rint(inverse[:2, 2]).astype(int)
    x1, y1 = np.rint((inverse @ (width, height, 1))[:2]).astype(int)
    pixels = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)

    left, top = max(0, x0), max(0, y0)
    right, bottom = min(image.shape[1], x1), min(image.shape[0], y1)
    if left < right and top < bottom:
        pixels[top - y0 : bottom - y0, left - x0 : right - x0] = image[top:bottom, left:right]
    return cv2.resize(pixels, (width, height))


def prepare_crop(frame, box):
    """ViTPose uses a 200-pixel scale unit and integer crop bounds."""
    if box is None or box[2] - box[0] < 10 or box[3] - box[1] < 10:
        box = (0, 0, frame.shape[1], frame.shape[0])
    center, w, h = box_center_size(box)
    aspect = POSE_SIZE[0] / POSE_SIZE[1]
    height = max(w * aspect, h)
    scale = np.array([height / aspect, height]) / 200.0 * 1.25
    # The detector takes RGB, while the Wan pose checkpoint takes BGR.
    image = crop(frame[..., ::-1], center, scale, POSE_SIZE)
    image = (image / 255.0 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    return image.transpose(2, 0, 1).astype(np.float32), center, scale


def estimate_pose(model, frame, box):
    image, center, scale = prepare_crop(frame, box)
    heatmaps = model(image[None])[0]
    points, scores = keypoints_from_heatmaps(heatmaps, center[None], scale[None] * 200)
    return np.column_stack((points[0], scores[0]))


def pose_metas(keypoints, width, height):
    """Normalize WholeBody points and add the two toe midpoints used by Wan."""
    metas = []
    for person in keypoints:
        points = person.copy()
        points[:, 0] /= width
        points[:, 1] /= height
        body = np.vstack((openpose_body(points), (points[17] + points[18]) / 2, (points[20] + points[21]) / 2))
        metas.append(
            {
                "width": width,
                "height": height,
                "keypoints_body": body,
                "keypoints_left_hand": points[LEFT_HAND],
                "keypoints_right_hand": points[RIGHT_HAND],
                "keypoints_face": points[FACE],
            }
        )
    return metas


class ViTPose:
    def __init__(self, detector_path, pose_path, device="cuda"):
        self.detector = OnnxModel(detector_path, device)
        self.model = OnnxModel(pose_path, device)

    def detect(self, frame):
        """Return the selected person's 133 pixel coordinates and confidence scores."""
        box = detect_person(self.detector, frame)
        return estimate_pose(self.model, frame, box)

    def __call__(self, frames):
        """Estimate one pose per frame for a sequence of equally sized RGB images."""
        height, width = frames[0].shape[:2]
        return pose_metas(map(self.detect, frames), width, height)


def valid_body_points(body):
    """Select confident body landmarks inside the normalized frame."""
    x, y, score = body.T
    return (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1) & np.isfinite(score) & (score >= 0.3)


def get_face_bboxes(kp2ds, scale, image_shape):
    h, w = image_shape
    kp2ds_face = kp2ds[:, :2] * (w, h)
    if not len(kp2ds_face) or not np.isfinite(kp2ds_face).all():
        return None

    min_x, min_y = np.min(kp2ds_face, axis=0)
    max_x, max_y = np.max(kp2ds_face, axis=0)

    initial_width = max_x - min_x
    initial_height = max_y - min_y

    if initial_width == 0 or initial_height == 0:
        return None
    expanded_area = initial_width * initial_height * scale

    new_width = np.sqrt(expanded_area * (initial_width / initial_height))
    new_height = np.sqrt(expanded_area * (initial_height / initial_width))

    delta_width = (new_width - initial_width) / 2
    delta_height = (new_height - initial_height) / 4

    expanded_min_x = max(min_x - delta_width, 0)
    expanded_max_x = min(max_x + delta_width, w)
    expanded_min_y = max(min_y - 3 * delta_height, 0)
    expanded_max_y = min(max_y + delta_height, h)

    return [int(expanded_min_x), int(expanded_max_x), int(expanded_min_y), int(expanded_max_y)]


def pose_pixels(meta):
    scale = (meta["width"], meta["height"], 1)
    return meta["keypoints_body"] * scale, meta["keypoints_left_hand"] * scale, meta["keypoints_right_hand"] * scale


def draw_pose(canvas, body, left_hand, right_hand):
    """Draw Wan's body and hands from pixel coordinates and confidence scores."""
    width = max(min(canvas.shape[:2]) // 200 - 1, 1)
    points = [(x, y) if score >= 0.5 else None for x, y, score in body]
    draw_body(canvas, points, WAN_LIMBS, LIMB_COLORS, JOINT_COLORS, width)

    hand_width = max(width // 2, 1)
    for hand in (left_hand, right_hand):
        points = [(int(x), int(y)) if score >= 0.5 and x >= 1 and y >= 1 else None for x, y, score in hand]
        draw_hand(canvas, points, HAND_COLORS, hand_width, hand_width)
    return canvas
