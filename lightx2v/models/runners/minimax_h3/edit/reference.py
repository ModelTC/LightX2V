"""Stream the driving video on H3's 24 fps timeline, keeping a single guide window in memory."""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import av
import numpy as np
import torch.nn.functional as F

from lightx2v.models.networks.minimax_h3.packing import FPS, FRAMES_PER_CHUNK, MIN_DURATION, align_num_frames, resolve_canvas_size, validate_t2av_geometry
from lightx2v.models.networks.minimax_h3.packing_ref2av import REFERENCE_OVERLAP, MiniMaxH3PreparedReference, decode_reference_audio, prepare_reference_waveform

_MIN_FRAMES = round(MIN_DURATION * FPS)
_EDIT_FRAMES = align_num_frames(5 * FPS)


@dataclass(frozen=True)
class EditWindow:
    start: int
    length: int
    trim: int
    keep: int


def plan_windows(count: int) -> list[EditWindow]:
    if count < 1:
        raise ValueError("The driving video contains no frames")
    windows = []
    start = 0
    while True:
        remaining = count - start
        # Absorb one extra H3 chunk in the final window to avoid a tiny continuation.
        valid = remaining if remaining <= _EDIT_FRAMES + FRAMES_PER_CHUNK else _EDIT_FRAMES
        trim = REFERENCE_OVERLAP if start else 0
        windows.append(EditWindow(start, align_num_frames(max(_MIN_FRAMES, valid)), trim, valid - trim))
        if valid == remaining:
            return windows
        start += valid - REFERENCE_OVERLAP


def _audio_slice(track, start, length, rate):
    offset = round(start * rate / FPS)
    samples = round(length * rate / FPS)
    part = track[:, offset : offset + samples]
    return F.pad(part, (0, samples - part.shape[-1])) if part.shape[-1] < samples else part


def prepare_reference_edit(request, rate):
    path = request.video_path[0]
    if not Path(path).is_file():
        raise ValueError(f"Expected a local driving video, got {path!r}")
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0)
        if fps <= 0:
            raise ValueError(f"Missing frame rate for {path}")
        native_count = stream.frames or sum(1 for _ in container.decode(stream))
    count = max(1, math.floor(native_count * (FPS / fps) + 0.5))
    if request.num_frames is not None:
        count = min(count, request.num_frames)
    windows = plan_windows(count)
    prompts = request.window_prompts
    if prompts is not None and (len(prompts) != len(windows) or any(not prompt.strip() for prompt in prompts)):
        raise ValueError(f"Expected {len(windows)} non-empty window_prompts for {count} frames, got {len(prompts)}")
    if request.size:
        if len(request.size) != 2 or min(request.size) <= 0:
            raise ValueError("size must contain a positive height and width")
        validate_t2av_geometry(_MIN_FRAMES, *request.size)

    def read_track(media, optional=False):
        decoded = decode_reference_audio(media, max_duration=count / FPS, optional_stream=optional)
        if decoded is not None:
            waveform = prepare_reference_waveform(*decoded, rate, count / FPS)
            return _audio_slice(waveform, 0, count, rate)

    return {
        "windows": windows,
        "fps": fps,
        "soundtrack": read_track(path, optional=True),
        "audio_references": [read_track(audio) for audio in request.audio_path],
    }


def _resized_frames(container, fps, size):
    # Same nearest-frame boundaries as resample_reference_frames, without decoding an entire movie into RAM.
    previous = 0
    scale = FPS / fps
    for index, frame in enumerate(container.decode(video=0), start=1):
        end = max(1, math.floor(index * scale + 0.5))
        if end == previous:
            continue
        turns = round(frame.rotation / 90) % 4
        if not size:
            size = resolve_canvas_size(frame.height, frame.width) if turns % 2 else resolve_canvas_size(frame.width, frame.height)
        height, width = reversed(size) if turns % 2 else size
        pixels = frame.reformat(width=width, height=height, format="rgb24", interpolation="LANCZOS").to_ndarray()
        if turns:
            pixels = np.rot90(pixels, -turns)
        for _ in range(end - previous):
            yield pixels
        previous = end


def iter_reference_requests(request, windows, fps, soundtrack, audio_references, rate):
    with av.open(request.video_path[0]) as container:
        frames = _resized_frames(container, fps, request.size)
        overlap = None
        for index, window in enumerate(windows):
            first = next(frames, None)
            if first is None:
                raise ValueError(f"Driving video ended before window {index + 1}")
            guide = np.empty((window.length, *first.shape), dtype=np.uint8)
            if window.trim:
                guide[: window.trim] = overlap
            guide[window.trim] = first
            valid = window.trim + window.keep
            for i in range(window.trim + 1, valid):
                pixels = next(frames, None)
                if pixels is None:
                    raise ValueError(f"Driving video ended at frame {window.start + i}, before its declared duration")
                guide[i] = pixels
            guide[valid:] = guide[valid - 1]
            overlap = guide[-REFERENCE_OVERLAP:].copy()
            reference = MiniMaxH3PreparedReference("video", frames=guide, has_audio=soundtrack is not None)
            if soundtrack is not None:
                reference.waveform = _audio_slice(soundtrack, window.start, window.length, rate)
            yield replace(
                request,
                prompt=request.window_prompts[index] if request.window_prompts else request.prompt,
                video_path=[reference],
                audio_path=[_audio_slice(track, window.start, window.length, rate) for track in audio_references],
                size=list(guide.shape[1:3]),
                num_frames=window.length,
                return_result_tensor=True,
            )
