"""Detect edits at native frame PTS before cutting the 24 fps training windows."""

from functools import lru_cache
from itertools import chain, islice

import numpy as np


@lru_cache(maxsize=None)
def _detector(device):
    from transnetv2_pytorch import TransNetV2

    class ShotDetector(TransNetV2):
        def _setup_deterministic_behavior(self):
            # The package otherwise resets process-wide RNG seeds and cuDNN settings.
            pass

    return ShotDetector(device=device).eval()


def _score_frames(frames, model):
    """Yield one prediction per real frame, with the model's 25-frame context on either side."""
    import torch

    first = next(frames, None)
    if first is None:
        raise ValueError("No decoded video frames")
    window = [first] * 25
    frames = chain([first], frames)
    while True:
        window.extend(islice(frames, 100 - len(window)))
        count = min(50, len(window) - 25)
        if count <= 0:
            return
        inputs = [rgb for _, rgb in window]
        inputs.extend([inputs[-1]] * (100 - len(inputs)))
        batch = torch.from_numpy(np.stack(inputs)).to(model.device)
        with torch.inference_mode():
            logits, _ = model(batch.unsqueeze(0))
            scores = logits[0, 25 : 25 + count, 0].sigmoid().tolist()
        for index, score in enumerate(scores, 25):
            yield window[index][0], score, window
        window = window[50:]


def _luma(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _correlation(left, right):
    a = (left - left.mean()).ravel()
    b = (right - right.mean()).ravel()
    return float(a @ b) / max(1.0, float(np.linalg.norm(a) * np.linalg.norm(b)))


def _is_flash(window, cut):
    # Check the original composition on both sides of a brief brightness pulse.
    radius = 0.15
    if window[0][0] > cut - radius or window[-1][0] < cut + radius:
        return False
    before = _luma(min(window, key=lambda f: abs(f[0] - (cut - radius)))[1])
    after = _luma(min(window, key=lambda f: abs(f[0] - (cut + radius)))[1])
    if _correlation(before, after) < 0.90:
        return False
    middle = [_luma(rgb) for pts, rgb in window if abs(pts - cut) < radius]
    peak = max(middle, key=np.median)
    # A new stationary shot or a cut to a white title should survive this test.
    return (
        np.median(peak) - max(np.median(before), np.median(after)) >= 16
        and max(_correlation(peak, before), _correlation(peak, after)) >= 0.75
    )


def _video_frames(container, stream):
    import av
    from av.video.reformatter import VideoReformatter

    origin = (container.start_time or 0) / av.time_base
    scaler = VideoReformatter()
    for frame in container.decode(stream):
        if frame.pts is None:
            raise ValueError("TransNetV2 requires decoded presentation timestamps")
        timestamp = float(frame.pts * frame.time_base) - origin
        yield timestamp, scaler.reformat(frame, width=48, height=27, format="rgb24", threads=1).to_ndarray()


def detect_video_shots(path, duration, device):
    import av

    cuts = []
    transition_start = None
    with av.open(str(path)) as container:
        stream = next(s for s in container.streams.video if not (s.disposition & s.disposition.attached_pic))
        stream.codec_context.thread_count = 2
        for timestamp, score, window in _score_frames(_video_frames(container, stream), _detector(device)):
            if not cuts:
                cuts.append(max(0.0, timestamp))
            if score > 0.4:
                if transition_start is None:
                    transition_start = timestamp
            elif transition_start is not None:
                # The first stable frame after the transition belongs to the next shot.
                flash = timestamp - transition_start <= 0.20 and _is_flash(window, timestamp)
                if not flash and cuts[-1] < timestamp < duration:
                    cuts.append(timestamp)
                transition_start = None
    cuts.append(duration)
    return [
        {
            "id": index,
            "start": start,
            "end": end,
            "text": "",
            "audio": "",
            "boundary_source": "transnetv2",
            "is_ground_truth": False,
        }
        for index, (start, end) in enumerate(zip(cuts, cuts[1:]), 1)
    ]
