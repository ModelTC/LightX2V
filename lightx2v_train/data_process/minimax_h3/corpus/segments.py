"""Plan fixed-length media windows and rebase timed source annotations."""

from __future__ import annotations

import copy
import math
import re
import subprocess
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from typing import Any


DURATION_BUCKETS = (4, 6, 8, 10, 12, 15)
MIN_DETECTED_SHOT_SECONDS = 0.35
_EPS = 1e-7
_SHOT_HEADER = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?Shot[ \t]+(?P<id>\d+)[ \t]*"
    r"\[[ \t]*(?P<start>\d+(?:\.\d+)?)[ \t]*s?[ \t]*[-–—][ \t]*"
    r"(?P<end>\d+(?:\.\d+)?)[ \t]*s?[ \t]*\][ \t]*:[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
_SECTION_HEADER = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:Characters|Shots)[ \t]*:[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_CHARACTER_HEADER = re.compile(r"^[ \t]*(?P<id><[^>\n]+>)[ \t]*:[ \t]*", re.MULTILINE)


def _number(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _interval(item: Mapping[str, Any]) -> tuple[float, float] | None:
    """Accept the canonical schema and CineDance's timestamp aliases."""
    for first, last in (("start", "end"), ("start_sec", "end_sec")):
        if item.get(first) is not None and item.get(last) is not None:
            return _number(item[first], first), _number(item[last], last)
    return None


def _transcript_segments(transcript: Any) -> list[dict[str, Any]]:
    if isinstance(transcript, Mapping):
        if _interval(transcript) is not None:
            return [dict(transcript)]
        for key in ("segments", "utterances", "transcript"):
            if key in transcript:
                return _transcript_segments(transcript[key])
        return []
    if isinstance(transcript, Sequence) and not isinstance(transcript, (str, bytes)):
        return [dict(item) for item in transcript if isinstance(item, Mapping) and _interval(item) is not None]
    return []


def parse_shot_prompt(text: str) -> dict[str, Any]:
    """Parse the first shot sequence, ignoring appended duplicate/split examples.

    Character descriptions and shot prose are retained verbatim.  No dialogue,
    speaker identity or scene description is inferred from prose.  A new
    Characters/Shots block or a restarted shot number ends the first sequence.
    Prompts without timestamped shots return an empty ``shots`` list.
    """
    headers = list(_SHOT_HEADER.finditer(text))
    if not headers:
        return {"characters": [], "shots": []}
    preamble = text[: headers[0].start()]
    character_headers = list(_CHARACTER_HEADER.finditer(preamble))
    characters = []
    for index, header in enumerate(character_headers):
        end = character_headers[index + 1].start() if index + 1 < len(character_headers) else len(preamble)
        description = preamble[header.end() : end]
        section = _SECTION_HEADER.search(description)
        if section:
            description = description[: section.start()]
        characters.append({"id": header["id"], "description": description.strip()})

    shots = []
    previous_id = -1
    for index, header in enumerate(headers):
        shot_id = int(header["id"])
        if shot_id <= previous_id:
            break
        end_offset = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        body = text[header.end() : end_offset]
        next_section = _SECTION_HEADER.search(body)
        if next_section:
            body = body[: next_section.start()]
        start, end = float(header["start"]), float(header["end"])
        if end <= start:
            raise ValueError(f"Shot {shot_id} has a non-positive duration")
        if shots and start < shots[-1]["start"] - _EPS:
            break
        shots.append({"id": shot_id, "start": start, "end": end, "text": body.strip(), "audio": ""})
        previous_id = shot_id
        if next_section:
            break
    return {"characters": characters, "shots": shots}


def duration_bucket(duration: float, buckets: Sequence[float] = DURATION_BUCKETS) -> float:
    """Return the smallest containing bucket; do not modify the duration."""
    duration = _number(duration, "duration")
    if duration <= 0:
        raise ValueError("duration must be positive")
    for bucket in sorted(buckets):
        if duration <= bucket + _EPS:
            return bucket
    raise ValueError(f"duration {duration} exceeds the largest duration bucket")


def detect_shots(video: str, duration: float, threshold: float = 0.30) -> list[dict[str, Any]]:
    """Estimate shot boundaries with FFmpeg's CPU scene filter.

    This is intended only for sources without trustworthy timed annotations.
    Detected cuts are heuristic, not ground truth.  The first decoded frame is
    time zero and every source interval is retained; zero detections means one
    valid shot.  Empty text deliberately requires segment-aware captioning.
    """
    duration = _number(duration, "duration")
    threshold = _number(threshold, "threshold")
    if duration <= 0 or not 0 <= threshold <= 1:
        raise ValueError("require duration > 0 and 0 <= threshold <= 1")
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-threads", "2", "-i", str(video),
        "-map", "0:v:0", "-filter_threads", "1", "-vf",
        f"setpts=PTS-STARTPTS,select='gt(scene,{threshold:.9g})',showinfo",
        "-an", "-f", "null", "-",
    ]
    completed = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(f"FFmpeg shot detection failed for {video}: {completed.stderr[-2000:]}")
    cuts = {0.0, duration}
    for line in completed.stderr.splitlines():
        if "showinfo" not in line:
            continue
        match = re.search(r"\bpts_time:([-+\d.eE]+)", line)
        if match:
            point = float(match.group(1))
            if math.isfinite(point) and _EPS < point < duration - _EPS:
                cuts.add(point)
    points = [0.0]
    for point in sorted(cuts - {0.0, duration}):
        if point - points[-1] >= MIN_DETECTED_SHOT_SECONDS and duration - point >= MIN_DETECTED_SHOT_SECONDS:
            points.append(point)
    points.append(duration)
    return [
        {
            "id": index,
            "start": start,
            "end": end,
            "text": "",
            "audio": "",
            "boundary_source": "ffmpeg_scene",
            "scene_threshold": threshold,
            "is_ground_truth": False,
        }
        for index, (start, end) in enumerate(zip(points, points[1:]), 1)
    ]


def _cropped_transcript(transcript: Any, start: float, end: float) -> list[dict[str, Any]]:
    cropped = []
    for index, utterance in enumerate(_transcript_segments(transcript)):
        left, right = _interval(utterance)
        if right <= start + _EPS or left >= end - _EPS:
            continue
        if left < start - _EPS or right > end + _EPS:
            cropped.append(
                {
                    "index": index,
                    "source_start": left,
                    "source_end": right,
                    "source_text": utterance.get("text", ""),
                    "start": round(max(left, start) - start, 9),
                    "end": round(min(right, end) - start, 9),
                    "cropped_start": left < start - _EPS,
                    "cropped_end": right > end + _EPS,
                }
            )
    return cropped


def _annotated_window_starts(first, last, frames, shift, shot_edges):
    start = first
    while start <= last:
        yield start
        end = start + frames
        pos = bisect_left(shot_edges, end)
        nearest = min(shot_edges[max(0, pos - 1):pos + 1], key=lambda frame: (abs(frame - end), frame), default=end)
        start = nearest if abs(nearest - end) <= shift else end


def _coherent_start(nominal, lower, upper, frames, shots, speech):
    """Prefer intact utterances, then intact shots, within the permitted movement."""
    candidates = {lower, upper, nominal}
    for left, right in (*shots, *speech):
        candidates.update(point for point in (left, right, left - frames, right - frames) if lower <= point <= upper)

    def score(start):
        end = start + frames
        broken = sum((left < start < right) + (left < end < right) for left, right in speech)
        spoken = sum(right - left for left, right in speech if start <= left and right <= end)
        intact = sum(right - left for left, right in shots if start <= left and right <= end)
        return -broken, spoken, intact, -abs(start - nominal), -start

    return max(candidates, key=score)


def _coverage_window_starts(first, last, frames, shift, shots, speech, max_windows):
    distance = last - first
    min_stride = max(1, frames - shift)
    # Add a tail window only if adjacent clips can share at most ``shift`` frames.
    count = min(max_windows, math.ceil((distance + frames) / frames), 1 + distance // min_stride)
    if count == 1:
        return [_coherent_start((first + last) // 2, first, last, frames, shots, speech)]

    starts = [first]
    # Cover every frame when possible. If a cap or a short remainder makes
    # full coverage impossible, distribute gaps across the source timeline.
    max_stride = frames
    if distance > (count - 1) * frames:
        max_stride = math.ceil(distance / (count - 1)) + shift
    for i in range(1, count - 1):
        target = first + round(distance * i / (count - 1))
        remaining = count - 1 - i
        lower = max(target - shift, starts[-1] + min_stride, last - remaining * max_stride)
        upper = min(target + shift, starts[-1] + max_stride, last - remaining * min_stride)
        nominal = min(max(target, lower), upper)
        starts.append(_coherent_start(nominal, lower, upper, frames, shots, speech))
    return [*starts, last]


def plan_clip_windows(
    duration: float,
    shots: Sequence[Mapping[str, Any]],
    *,
    fps: int,
    num_frames: int,
    start_time: float = 0.0,
    anchor_shots: bool = False,
    transcript: Any = None,
    max_windows: int = 12,
) -> list[dict[str, Any]]:
    """Plan full clips on the shared audio/video timeline, with exclusive ends.

    CineDance retains its annotated shot anchors. Other sources cover both
    ends when two or more windows fit with at most half a second of overlap.
    A very long source contributes at most ``max_windows`` spread across it.
    """
    if fps <= 0 or num_frames <= 0 or max_windows <= 0:
        raise ValueError("fps, num_frames and max_windows must be positive")
    # ffprobe timestamps are rounded to microseconds.
    first = math.ceil((start_time - 1e-6) * fps)
    stop = math.floor((start_time + duration + 1e-6) * fps)
    last = stop - num_frames
    if first > last:
        return []
    shift = min(fps // 2, num_frames // 2)
    shot_frames = [(round(left * fps), round(right * fps)) for left, right in map(_interval, shots)]
    if anchor_shots:
        boundaries = sorted({left for left, _ in shot_frames if first <= left <= last})
        starts = _annotated_window_starts(first, last, num_frames, shift, boundaries)
    else:
        speech = [(round(left * fps), round(right * fps)) for left, right in map(_interval, _transcript_segments(transcript))]
        starts = _coverage_window_starts(first, last, num_frames, shift, shot_frames, speech, max_windows)
    return [
        {
            "id": index,
            "start": start / fps,
            "end": (start + num_frames) / fps,
            "duration": num_frames / fps,
            "source_start_frame": start,
            "source_end_frame": start + num_frames,
            "fps": fps,
        }
        for index, start in enumerate(starts, 1)
    ]


def _word_text(words: Sequence[Mapping[str, Any]]) -> str:
    tokens = [str(word.get("word", word.get("text", ""))) for word in words]
    if any(token != token.strip() for token in tokens):
        return "".join(tokens).strip()
    return " ".join(tokens).strip()


def _slice_tree(value: Any, start: float, end: float, *, transcript: bool = False) -> Any:
    """Slice timed nested metadata without changing IDs or media path strings."""
    if isinstance(value, list):
        result = [_slice_tree(item, start, end, transcript=transcript) for item in value]
        return [item for item in result if item is not None]
    if not isinstance(value, Mapping):
        return copy.deepcopy(value)
    interval = _interval(value)
    if interval is not None:
        left, right = interval
        if right <= start + _EPS or left >= end - _EPS:
            return None
    result = {key: _slice_tree(item, start, end, transcript=transcript) for key, item in value.items()}
    if interval is None:
        # A document-level ASR text must describe the retained utterances.
        if transcript:
            has_timed_children = False
            for key in ("segments", "utterances", "transcript"):
                if isinstance(result.get(key), list) and "text" in result:
                    has_timed_children = True
                    result["source_text"] = value["text"]
                    result["text"] = " ".join(str(item.get("text", "")) for item in result[key] if isinstance(item, Mapping)).strip()
                    break
            if "text" in result and not has_timed_children:
                result["source_text"] = value["text"]
                result["text"] = ""
                result["needs_transcription"] = True
        return result
    left, right = interval
    local_start, local_end = round(max(start, left) - start, 9), round(min(end, right) - start, 9)
    result["start"], result["end"] = local_start, local_end
    for first, last in (("start_sec", "end_sec"),):
        if first in value or last in value:
            result[first], result[last] = local_start, local_end
    if "duration" in value:
        result["duration"] = round(local_end - local_start, 9)
    cropped = left < start - _EPS or right > end + _EPS
    if cropped:
        result.update(
            cropped=True,
            cropped_start=left < start - _EPS,
            cropped_end=right > end + _EPS,
            source_start=left,
            source_end=right,
        )
        if transcript and "text" in value:
            result["source_text"] = value["text"]
            if isinstance(result.get("words"), list) and result["words"]:
                result["text"] = _word_text(result["words"])
            else:
                # Without alignment, pretending the full sentence is audible
                # in each half would fabricate a transcript.  Retain evidence.
                result["text"] = ""
                result["needs_transcription"] = True
    return result


def slice_annotations(record: Mapping[str, Any], segment: Mapping[str, Any]) -> dict[str, Any]:
    """Copy annotations into the actual segment timeline, retaining provenance.

    Speaker/character IDs remain stable and shots are numbered from one.  Timed
    nested audio and speaker entries are clipped using the same absolute source
    interval.  Media paths are retained as source references: the caller must
    supply the actual extracted segment media paths after cutting video/audio.

    Cropped utterances with word alignment get a matching partial transcript.
    Without words, the source sentence is retained in ``source_text`` and
    ``cropped_segments`` but ``text`` is empty with ``needs_transcription=True``.
    No partial sentence or new scene description is invented.
    """
    interval = _interval(segment)
    if interval is None:
        raise ValueError("segment needs start/end or start_sec/end_sec")
    start, end = interval
    if start < 0 or end <= start:
        raise ValueError("segment must have 0 <= start < end")
    result = copy.deepcopy(dict(record))
    local_shots = []
    for index, shot in enumerate(record.get("shots", []), 1):
        interval = _interval(shot)
        if interval is None:
            raise ValueError("every shot needs start/end or start_sec/end_sec")
        if "fps" in segment:
            # Source annotations may round a frame's timestamp to hundredths of
            # a second. A cut on that frame should have an exact local boundary.
            fps = segment["fps"]
            edges = {segment["source_start_frame"]: start, segment["source_end_frame"]: end}
            left, right = (edges.get(round(value * fps), value) for value in interval)
            shot = {**shot, "start": left, "end": right}
            if right <= left:
                continue
        local = _slice_tree(shot, start, end)
        if local is None:
            continue
        local["source_shot_id"] = shot.get("source_shot_id", shot.get("id", shot.get("shot_id", shot.get("shot_no", index))))
        local["id"] = len(local_shots) + 1
        local["shot_id"] = local["id"]
        if "shot_no" in local:
            local["shot_no"] = local["id"]
        if "number" in local:
            local["number"] = local["id"]
        local_shots.append(local)
    result["shots"] = local_shots
    for key in ("transcript", "transcripts", "speakers", "audio", "audio_segments", "scenes"):
        if key in record:
            is_transcript = key in ("transcript", "transcripts")
            if is_transcript and isinstance(record[key], str) and record[key].strip():
                result[key] = {"text": "", "source_text": record[key], "needs_transcription": True}
            else:
                result[key] = _slice_tree(record[key], start, end, transcript=is_transcript)
    result["cropped_segments"] = _cropped_transcript(record.get("transcript", record.get("transcripts")), start, end)
    result["source_start"], result["source_end"] = start, end
    result["start"], result["end"] = 0.0, round(end - start, 9)
    result["duration"] = round(end - start, 9)
    result["content_duration"] = result["duration"]
    if "start_sec" in record or "end_sec" in record:
        result["start_sec"], result["end_sec"] = 0.0, result["duration"]
    result["duration_bucket"] = segment.get("duration_bucket")
    if result["duration_bucket"] is None and result["duration"] <= DURATION_BUCKETS[-1] + _EPS:
        result["duration_bucket"] = duration_bucket(result["duration"])
    return result


def audit_annotated_cuts(shots, detected, tolerance=0.5):
    """Compare internal cut times over the annotated span using one-to-one matches."""
    if not shots:
        raise ValueError("The timing audit requires annotated shots")
    intervals = sorted(_interval(s) for s in shots)
    start, end = intervals[0][0], max(right for _, right in intervals)
    annotated = [left for left, _ in intervals[1:]]
    measured = [s["start"] for s in detected[1:] if start + tolerance < s["start"] < end - tolerance]
    pairs = []
    i = j = 0
    while i < len(annotated) and j < len(measured):
        delta = measured[j] - annotated[i]
        if abs(delta) <= tolerance:
            pairs.append([annotated[i], measured[j]])
            i += 1
            j += 1
        elif delta < 0:
            j += 1
        else:
            i += 1
    count = len(annotated) + len(measured)
    f1 = 2 * len(pairs) / count if count else 1.0
    return {"annotated": annotated, "detected": measured, "matched": pairs, "tolerance_s": tolerance,
            "f1": round(f1, 4), "review_required": f1 < 0.70}
