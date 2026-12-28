# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Transfer Wan Animate motion to the proportions and canvas of a reference pose."""

import math

import numpy as np

from tools.preprocess.wan_animate.vitpose import WAN_LIMBS

HIPS = [8, 11]
ANKLES = [10, 13]
WRISTS = [4, 7]
PAIRED_LIMBS = ((0, 1), (2, 4), (3, 5), (6, 9), (7, 10), (8, 11), (17, 18))


def _canvas_size(pose):
    return np.array([pose["width"], pose["height"]])


def _body_pixels(pose, scale=1.0):
    # The reference canvas is rounded down before measuring its bones.
    size = np.trunc(_canvas_size(pose) * scale)
    return pose["keypoints_body"][:, :2] * size


def _length(vector):
    x, y = vector
    return (x**2 + y**2) ** 0.5


def _bone_lengths(points):
    return np.array([_length(points[a] - points[b]) for a, b in WAN_LIMBS])


def _body_scale(driver, reference):
    """Match nose-to-ankle height, then nose-to-hip height, then canvas area."""
    src = np.asarray(driver["keypoints_body"], dtype=np.float64)
    dst = np.asarray(reference["keypoints_body"], dtype=np.float64)
    for pair in (ANKLES, HIPS):
        indices = [0, *pair]
        if (src[indices, 2] > 0.5).all() and (dst[indices, 2] > 0.5).all():
            src_height = driver["height"] * abs(src[pair, 1].mean() - src[0, 1])
            dst_height = reference["height"] * abs(dst[pair, 1].mean() - dst[0, 1])
            if src_height == 0 or dst_height == 0:
                raise ValueError("Cannot retarget a pose with zero body height")
            return src_height / dst_height, False
    return np.sqrt(driver["width"] * driver["height"]) / np.sqrt(reference["width"] * reference["height"]), True


def _edit_scale(original, edited):
    """Compensate for a change in subject size after editing on the same canvas."""

    def widths(pose):
        body = np.asarray(pose["keypoints_body"], dtype=np.float64)
        head = np.ptp(body[[0, 14, 15, 16, 17], 0])
        shoulders = _length((body[5, :2] - body[2, :2]) * _canvas_size(pose))
        return np.array([head, shoulders])

    measured = widths(edited)
    if (measured == 0).any():
        raise ValueError("Cannot measure head and shoulder widths in the edited pose")
    return (widths(original) / measured).max()


def _calibrate(driver, reference, edited_pair):
    scale, _ = _body_scale(driver, reference)
    target = _body_pixels(reference, scale)
    src_factor = dst_factor = 1.0
    if edited_pair is None:
        source = _body_pixels(driver)
        measured_target = target
    else:
        # Edits supply proportions only. The original poses still determine placement.
        driver_edit, reference_edit = edited_pair
        edit_scale, used_area = _body_scale(driver_edit, reference_edit)
        source = _body_pixels(driver_edit)
        measured_target = _body_pixels(reference_edit, edit_scale)
        if used_area:
            src_factor = _edit_scale(driver, driver_edit)
            dst_factor = _edit_scale(reference, reference_edit)

    src_lengths = _bone_lengths(source)
    dst_lengths = _bone_lengths(measured_target)
    valid = src_lengths > 0
    if not valid[:2].all() or src_factor == 0:
        raise ValueError("Cannot estimate shoulder proportions from the driving pose")

    # A collapsed limb has no measurable ratio. Use the mean shoulder ratio before pairing sides.
    ratios = np.empty_like(src_lengths)
    ratios[valid] = dst_lengths[valid] * dst_factor / src_lengths[valid] / src_factor
    ratios[~valid] = ratios[:2].mean()

    for left, right in PAIRED_LIMBS:
        ratios[left] = ratios[right] = max(ratios[left], ratios[right])
    for left, right in ((13, 15), (14, 16)):  # Eyes and ears
        ratios[left] = ratios[right] = (ratios[left] + ratios[right]) / 2
    return scale, target, ratios


def rescale_skeleton(points, ratios):
    """Rebuild a pixel skeleton in parent-first order using the original bone directions."""
    lengths = _bone_lengths(points) * ratios
    for foot, calf in ((17, 11), (18, 8)):
        lengths[foot] = min(lengths[foot], lengths[calf] / 2)

    result = points.copy()
    for (parent, child), length in zip(WAN_LIMBS, lengths, strict=True):
        dx, dy = points[parent] - points[child]
        # Keep Wan's degree conversion. Its rounding affects integer joint and wrist pixels.
        angle = math.radians(math.degrees(math.atan2(dy, dx)))
        step = np.array([math.cos(angle), math.sin(angle)]) * length
        result[child] = result[parent] - step
    return result


def _offset(first, target, driver, reference):
    """Anchor the hips and ground when visible in both poses, otherwise use the neck."""
    for pose in (driver, reference):
        joints = pose["keypoints_body"][HIPS + ANKLES]
        if not ((joints[:, 1] <= 1) & (joints[:, 2] >= 0.4)).all():
            return first[1] - target[1]

    ground = (target[ANKLES, 1] + target[[19, 18], 1]) / 2
    return np.array([first[HIPS, 0].mean() - target[HIPS, 0].mean(), first[ANKLES, 1].max() - ground.max()])


def _retarget_hands(pose, source, target, ratio):
    # Wan's two wrist slots are ordered right, left.
    hands = np.array([pose["keypoints_right_hand"], pose["keypoints_left_hand"]], dtype=np.float64)
    visible = hands[:, :, 2] >= 0.4
    size = _canvas_size(pose)
    xy = hands[:, :, :2]
    scaled = (xy * ratio - xy[:, :1] * (ratio - 1)) * size
    # Wan uses normalized (-1, -1) for an undetected hand root in the distance test.
    roots = np.where(visible[:, :1], scaled[:, 0], -size)

    wrists = source[WRISTS]
    offsets = target[WRISTS] - wrists + np.where(visible[:, :1], wrists - roots, 0)
    # Assign hands by proximity after computing the offset for each wrist slot.
    if _length(wrists[0] - roots[0]) > _length(wrists[1] - roots[0]):
        scaled, hands, visible = scaled[::-1], hands[::-1], visible[::-1]
    pixels = np.trunc(scaled + offsets[:, None, :])
    result = np.concatenate((pixels, hands[:, :, 2:]), axis=2)
    return np.where(visible[:, :, None], result, 0)


def retarget_poses(poses, reference, edited_pair=None):
    """Calibrate on the first driving pose and return body and hand points in reference pixels."""
    driver = poses[0]
    scale, target, ratios = _calibrate(driver, reference, edited_pair)
    size = _canvas_size(reference)
    hand_ratio = ratios[0] / scale
    results = []
    for index, pose in enumerate(poses):
        source = _body_pixels(pose)
        rebuilt = rescale_skeleton(source, ratios)
        if index == 0:
            offset = _offset(rebuilt, target, driver, reference)
        pixels = (rebuilt - offset) / scale
        hands = _retarget_hands(pose, source, pixels, hand_ratio)
        # Match the rounding of Wan's normalized body landmarks before drawing.
        body = np.column_stack((pixels / size * size, pose["keypoints_body"][:, 2]))
        results.append((body, hands[0], hands[1]))
    return results
