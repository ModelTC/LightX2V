# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Prepare a DWPose or Canny control video for LTX-2.3 v2av."""

import argparse
import math
import sys
from contextlib import closing
from functools import partial
from itertools import chain
from pathlib import Path

import av
import cv2
from loguru import logger

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lightx2v.utils.video_io import add_x264_stream  # noqa: E402
from tools.preprocess.video import VideoSampler, calculate_new_size, padding_resize, read_image, video_output  # noqa: E402


def canny_edges(frame, blur, thresholds):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    if blur >= 3:
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    edges = cv2.Canny(gray, *thresholds)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


def prepare_control_video(video_path, output, transform, *, reference, area, fps, num_frames):
    """Apply a per-frame RGB transform on the LTX canvas and write a silent MP4."""
    video = VideoSampler(video_path, fps)
    # LTX uses one initial frame followed by blocks of eight.
    blocks = round((video.num_frames - 1) / 8)
    if num_frames > 0:
        blocks = min(blocks, (num_frames - 1) // 8)
    count = 1 + 8 * blocks
    interpolation = cv2.INTER_LINEAR if reference else None

    # LTX samples at the requested rate but writes an integer FPS to the control MP4.
    rate = round(video.fps)
    with closing(video.frames(count)) as frames, video_output(output, count) as path, av.open(path, mode="w") as container:
        first = next(frames)
        source_h, source_w = (read_image(reference) if reference else first).shape[:2]
        width, height = calculate_new_size(source_w, source_h, math.prod(area), divisor=32)
        stream = add_x264_stream(container, rate, width, height, options=None)
        for frame in chain((first,), frames):
            canvas = padding_resize(frame, height, width, interpolation)
            pixels = transform(canvas)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        container.mux(stream.encode())
    logger.info("Saved {} ({}x{}, {} frames at {} FPS)", output, width, height, count, rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pose", "canny"), default="pose")
    parser.add_argument("--video", required=True, help="Driving video")
    parser.add_argument("--reference", help="Match the canvas aspect ratio to this image instead of the video")
    parser.add_argument("--output", type=Path, required=True, help="Output control video (.mp4)")
    parser.add_argument("--area", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(1280, 720), help="Target pixel area, preserving aspect ratio")
    parser.add_argument("--fps", type=int, default=24, help="Sampling rate (default 24, -1 for source FPS)")
    parser.add_argument("--frames", type=int, default=-1, help="Frame limit rounded down to 8k + 1. By default the full clip rounds to the nearest 8k + 1.")
    parser.add_argument("--weights", type=Path, help="DWPose directory for pose mode")
    parser.add_argument("--device", default="cuda", help="DWPose device, e.g. cuda:0 or cpu")
    parser.add_argument("--hands", action="store_true", help="Draw hand skeletons")
    parser.add_argument("--face", action="store_true", help="Draw face landmarks")
    parser.add_argument("--blur", type=int, default=5, help="Gaussian kernel before Canny (default 5, 0 disables blur)")
    parser.add_argument("--thresholds", type=int, nargs=2, default=(100, 200), metavar=("LOW", "HIGH"), help="Canny thresholds (default 100 200)")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must be an MP4 file")

    if args.mode == "pose":
        if not args.weights:
            parser.error("--weights is required for pose mode")
        from tools.preprocess.ltx_control.dwpose import DWPose

        detector = DWPose(args.weights / "det/yolox_l.onnx", args.weights / "pose2d/dw-ll_ucoco_384.onnx", args.device)
        transform = partial(detector, include_hands=args.hands, include_face=args.face)
    else:
        blur = args.blur + 1 if args.blur > 0 and args.blur % 2 == 0 else args.blur
        transform = partial(canny_edges, blur=blur, thresholds=args.thresholds)
    prepare_control_video(args.video, args.output, transform, reference=args.reference, area=args.area, fps=args.fps, num_frames=args.frames)


if __name__ == "__main__":
    main()
