# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Prepare pose, face and optional replacement videos for Wan2.2 Animate."""

import argparse
import math
import sys
from contextlib import closing
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from loguru import logger

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.preprocess.video import VideoSampler, calculate_new_size, padding_resize, read_image, resize_by_area, video_output  # noqa: E402
from tools.preprocess.wan_animate.retarget import retarget_poses  # noqa: E402
from tools.preprocess.wan_animate.vitpose import ViTPose, draw_pose, get_face_bboxes, pose_pixels, valid_body_points  # noqa: E402


def write_video(path, frames, fps, count):
    # ImageIO's own context manager skips close() when frame generation fails.
    with video_output(path, count) as output:
        with closing(imageio.get_writer(output, fps=fps, codec="libx264", quality=None, macro_block_size=1)) as writer:
            for frame in frames:
                writer.append_data(frame)


def face_frames(frames, poses, valid):
    for index, (frame, pose, detected) in enumerate(zip(frames, poses, valid, strict=True)):
        box = get_face_bboxes(pose["keypoints_face"], scale=1.3, image_shape=frame.shape[:2]) if detected else None
        if box is not None:
            x1, x2, y1, y2 = box
            if x1 < x2 and y1 < y2:
                yield cv2.resize(frame[y1:y2, x1:x2], (512, 512))
                continue
        logger.warning("Frame {}: no valid face crop, using a black frame", index)
        yield np.zeros((512, 512, 3), dtype=np.uint8)


def has_valid_body(pose):
    return np.count_nonzero(valid_body_points(pose["keypoints_body"])) >= 4


def calibration_pose(detector, image_path, canvas):
    height, width = canvas.shape[:2]
    image = padding_resize(read_image(image_path), height, width, cv2.INTER_LINEAR)
    pose = detector([image])[0]
    if not has_valid_body(pose):
        raise ValueError(f"No valid body pose in calibration image {image_path}")
    return pose


def prepare(args):
    video = VideoSampler(args.video, args.fps)
    area = math.prod(args.area)
    samples = video.frames(video.num_frames)
    if args.mode == "replace":
        # Pose, background and mask share the driving canvas.
        frames = [resize_by_area(frame, area, divisor=16) for frame in samples]
    else:
        reference = read_image(args.reference)
        frames = list(samples)

    detector = ViTPose(args.weights / "det/yolov10m.onnx", args.weights / "pose2d/vitpose_h_wholebody.onnx", args.device)
    logger.info("Estimating poses for {} frames", len(frames))
    poses = detector(frames)
    valid = [has_valid_body(pose) for pose in poses]
    indices = np.flatnonzero(valid)
    if not len(indices):
        raise ValueError("No valid human body keypoints detected in driving video")
    if args.trim_tail:
        end = indices[-1] + 1
        if end < len(frames):
            logger.info("Dropping {} trailing frames without a valid pose", len(frames) - end)
            frames, poses, valid = frames[:end], poses[:end], valid[:end]

    if args.mode == "retarget":
        if not valid[0]:
            raise ValueError("Retargeting requires a valid body pose in the first driving frame")
        canvas = resize_by_area(reference, area, divisor=16)
        reference_pose = detector([canvas])[0]
        if not has_valid_body(reference_pose):
            raise ValueError(f"No valid body pose in reference image {args.reference}")
        edited_pair = None
        if args.calibration:
            driver_image, reference_image = args.calibration
            edited_pair = (calibration_pose(detector, driver_image, frames[0]), calibration_pose(detector, reference_image, canvas))
        points = retarget_poses(poses, reference_pose, edited_pair)
    else:
        canvas = frames[0]
        points = map(pose_pixels, poses)

    skeletons = (draw_pose(np.zeros_like(canvas), *pose) for pose in points)
    if args.mode == "animate":
        # Draw at the driving resolution before fitting the reference canvas.
        width, height = calculate_new_size(reference.shape[1], reference.shape[0], area, divisor=16)
        skeletons = (padding_resize(frame, height, width, cv2.INTER_LINEAR) for frame in skeletons)
    elif args.mode == "replace":
        from sam2.build_sam import build_sam2_video_predictor

        from tools.preprocess.wan_animate.replacement import replacement_masks

        predictor = build_sam2_video_predictor("configs/sam2/sam2_hiera_l.yaml", args.weights / "sam2/sam2_hiera_large.pt", device=args.device)
        kernel, iterations = args.mask_dilation or (7, 3)
        columns, rows = args.mask_grid or (1, 1)
        masks = replacement_masks(predictor, frames, poses, valid, iterations, kernel, columns, rows)

    count = len(frames)
    write_video(args.output / "src_face.mp4", face_frames(frames, poses, valid), video.fps, count)
    write_video(args.output / "src_pose.mp4", skeletons, video.fps, count)
    if args.mode == "replace":
        backgrounds = (frame * (1 - mask[:, :, None]) for frame, mask in zip(frames, masks, strict=True))
        mask_frames = (cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2RGB) for mask in masks)
        write_video(args.output / "src_bg.mp4", backgrounds, video.fps, count)
        write_video(args.output / "src_mask.mp4", mask_frames, video.fps, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("animate", "retarget", "replace"), default="animate")
    parser.add_argument("--weights", required=True, type=Path, help="Wan process_checkpoint directory")
    parser.add_argument("--video", required=True, help="Driving video")
    parser.add_argument("--reference", help="Character image for animate or retarget")
    parser.add_argument("--output", required=True, type=Path, help="Directory for the conditioning videos")
    parser.add_argument("--area", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(1280, 720), help="Target pixel area, preserving aspect ratio")
    parser.add_argument("--fps", type=int, default=30, help="Sampling rate (default 30, -1 for source FPS)")
    parser.add_argument("--device", default="cuda", help="Inference device, e.g. cuda:0 or cpu")
    parser.add_argument("--trim-tail", action="store_true", help="Drop consecutive frames without a valid pose at the end")
    parser.add_argument("--calibration", nargs=2, metavar=("DRIVER", "REFERENCE"), help="Edited image pair for retargeting proportions")
    parser.add_argument("--mask-dilation", nargs=2, type=int, metavar=("KERNEL", "ITERATIONS"), help="Replacement mask dilation (default 7 3)")
    parser.add_argument("--mask-grid", nargs=2, type=int, metavar=("COLUMNS", "ROWS"), help="Replacement mask grid (default 1 1)")
    args = parser.parse_args()
    if args.mode != "replace" and not args.reference:
        parser.error("--reference is required for animate and retarget")
    if args.calibration and args.mode != "retarget":
        parser.error("--calibration requires --mode retarget")
    if args.mode != "replace" and (args.mask_dilation or args.mask_grid):
        parser.error("Mask options require --mode replace")
    prepare(args)


if __name__ == "__main__":
    main()
