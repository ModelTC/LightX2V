"""Candidate-blind visual evidence shared by all prompts for a target clip."""

from collections import OrderedDict
from concurrent.futures import Future
from io import BytesIO
import hashlib
import json
import math
from pathlib import Path
from threading import Lock

import requests

from .omni_caption import TEXT, call, data_part, object_schema


BLIND = """Observe the target clip without any caption. Each row of the contact sheet shows
actual first, middle and last frames of an interval in chronological order. Identify visible
actions and changes, ordered in time. Distinguish intent from completion. Describe how scene
landmarks move across the screen. The optional image-registration data report broad, coherent
feature displacement. In a stationary scene, leftward landmark drift is consistent with camera
movement to the right, and vice versa. This alone cannot distinguish a dolly from a pan or
identify subject motion. Report uncertainty and avoid imagined events. Answer in concise English."""
STILL = """You see one still photograph with no preceding or following context. Describe the
subject's hands, held/released objects, the surfaces actually visible, contact and object
relationships. If an enclosure is present, report the surfaces and any actually exposed
interior. Distinguish clear visibility from darkness, occlusion and offscreen contents.
No inferred actions or intentions. Answer in concise English."""
BLIND_VERSION = "blind-global-registration-endframe-v1"


def video_options(record):
    frames = record["num_frames"]
    sampled = min(42, frames)
    fps = record["fps"] * (sampled - 1) / (frames - 1)
    return {"media_io_kwargs": {"video": {"num_frames": sampled}},
            "mm_processor_kwargs": {"use_audio_in_video": False, "fps": fps, "second_per_grid_ts": [2 / fps],
                                    "size": {"shortest_edge": 65536, "longest_edge": 262144}}}


def frame_displacement(before, after):
    """Median-image motion via a similarity transform fitted to spatially distributed inliers."""
    import cv2
    import numpy as np

    height, width = before.shape
    points = cv2.goodFeaturesToTrack(before, 300, .02, 7)
    if points is None or len(points) < 16:
        return None
    traced, tracked, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
    valid = tracked.ravel().astype(bool)
    initial, final = points[valid].reshape(-1, 2), traced[valid].reshape(-1, 2)
    if len(initial) < 16:
        return None
    transform, inlier = cv2.estimateAffinePartial2D(initial, final, method=cv2.RANSAC, ransacReprojThreshold=2)
    if transform is None or inlier.mean() < .72:
        return None
    support = initial[inlier.ravel().astype(bool)]
    if len(support) < 16 or np.ptp(support[:, 0]) < .55 * width or np.ptp(support[:, 1]) < .4 * height:
        return None
    center = np.array([width / 2, height / 2])
    shift = transform @ [*center, 1] - center
    return shift / [width, height]


def stable_drift(frames, indices):
    import numpy as np

    moves = [frame_displacement(frames[i], frames[j]) for i, j in zip(indices, indices[1:])]
    reliable = [m for m in moves if m is not None]
    if len(reliable) < 3 or len(reliable) < .7 * len(moves):
        return []
    moves = np.array(reliable)
    directions = []
    for axis, labels in enumerate((("left", "right"), ("up", "down"))):
        median = float(np.median(moves[:, axis]))
        if abs(median) > .003 and (np.sign(moves[:, axis]) == np.sign(median)).mean() > .8:
            directions.append(f"{labels[int(median > 0)]} ({abs(median):.1%} of frame per 8 frames)")
    return directions


def jpeg(image):
    out = BytesIO()
    image.save(out, "JPEG", quality=92)
    return data_part("image", "image/jpeg", out.getvalue())


def read_evidence_frames(record):
    import av
    from PIL import Image, ImageDraw

    fps, count = record["fps"], record["num_frames"]
    bounds = [(max(0, math.ceil(s["start"] * fps - 1e-6)), min(count, math.ceil(s["end"] * fps - 1e-6)) - 1)
              for s in record["shots"]]
    bounds = [(start, end) for start, end in bounds if end >= start]
    slots = min(4, len(bounds))
    selected = [bounds[round(i * (len(bounds) - 1) / max(1, slots - 1))] for i in range(slots)]
    triplets = [(a, (a + b) // 2, b) for a, b in selected]
    thumbs = {idx for triplet in triplets for idx in triplet}
    indices = [range(a, b + 1, 8) for a, b in bounds]
    tracking = {idx for part in indices for idx in part}
    gray, stills = {}, {}
    last = None
    with av.open(record["teacher_video"]) as source:
        for i, frame in enumerate(source.decode(video=0)):
            if i in thumbs or i == count - 1:
                image = frame.to_image()
                if i == count - 1:
                    last = image.copy() if i in thumbs else image
                    last.thumbnail((960, 960), Image.Resampling.LANCZOS)
                if i in thumbs:
                    image.thumbnail((332, 204), Image.Resampling.LANCZOS)
                    stills[i] = image
            if i in tracking:
                gray[i] = frame.reformat(width=400, height=max(8, round(400 * frame.height / frame.width)),
                                         format="gray").to_ndarray()
    sheet = Image.new("RGB", (1008, 230 * len(triplets)), "#202020")
    draw = ImageDraw.Draw(sheet)
    for row, triplet in enumerate(triplets):
        for col, idx in enumerate(triplet):
            image = stills[idx]
            x, y = col * 336, row * 230
            sheet.paste(image, (x + (336 - image.width) // 2, y + 22))
            draw.text((x + 3, y + 2), f"{idx / fps:.3f} s", fill="white")
    if last is None:
        raise ValueError(f"Final frame {count - 1} missing from {record['teacher_video']}")
    motion = []
    for (a, b), part in zip(bounds, indices):
        drift = stable_drift(gray, part)
        if drift:
            motion.append({"interval_s": [round(a / fps, 3), round(b / fps, 3)], "image_feature_drift": drift})
    return jpeg(sheet), jpeg(last), motion


def observe_blind(record, endpoint):
    sheet, last, motion = read_evidence_frames(record)
    video = data_part("video", "video/mp4", Path(record["teacher_video"]).read_bytes())
    with requests.Session() as session:
        session.trust_env = False
        clip = call(session, endpoint, BLIND, [video, sheet, {"type": "text", "text": json.dumps(motion)}],
                    object_schema(actions=TEXT, final_state=TEXT, motion=TEXT), max_tokens=500, length_retry_tokens=1200, seed=0,
                    **video_options(record))
        del video, sheet
        still = call(session, endpoint, STILL, [last, {"type": "text", "text": "Describe this still."}],
                     object_schema(appearance=TEXT, physical_state=TEXT, occluded=TEXT), max_tokens=400, seed=0,
                     mm_processor_kwargs={"size": {"shortest_edge": 65536, "longest_edge": 589824}})
    return {"chronological_observation": clip, "last_frame_observation": still, "measured_drift": motion}


def rubric_signature():
    return [BLIND_VERSION, BLIND, STILL]


class BlindEvidenceCache:
    """Share observations across active and adjacent task variants, including legacy cache hits."""

    def __init__(self, model):
        self.model = str(model)
        self.pending = {}
        self.recent = OrderedDict()
        self.lock = Lock()

    def get(self, record, video_digest, endpoint):
        inputs = [rubric_signature(), self.model, video_digest, record["fps"], record["num_frames"],
                  [(s["start"], s["end"]) for s in record["shots"]]]
        identity = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
        with self.lock:
            if identity in self.recent:
                self.recent.move_to_end(identity)
                return self.recent[identity]
            future = self.pending.get(identity)
            if future is None:
                future = self.pending[identity] = Future()
                leader = True
            else:
                leader = False
        if not leader:
            return future.result()
        try:
            path = Path(record["teacher_video"]).with_name("score_blind_visual.json")
            try:
                cached = json.loads(path.read_text())
            except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
                cached = None
            if isinstance(cached, dict) and cached.get("fingerprint") == identity and "observation" in cached:
                observation = cached["observation"]
            else:
                observation = observe_blind(record, endpoint)
            with self.lock:
                self.recent[identity] = observation
                if len(self.recent) > 64:
                    self.recent.popitem(last=False)
            future.set_result(observation)
            return observation
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                self.pending.pop(identity)
