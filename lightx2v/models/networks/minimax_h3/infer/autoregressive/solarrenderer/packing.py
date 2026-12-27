"""Frame-aligned Solar observations and its block-causal visibility plan."""

from dataclasses import replace

import numpy as np
import torch

from ....packing import MiniMaxH3PackedSequence, build_packed_sequence


def build_solar_layout(tags, frames, height, width, audio_frames, first_frame):
    base = build_packed_sequence(tags, frames, height, width, audio_frames)
    text = len(tags)
    per_frame = height * width // 4
    target_positions = base.position_ids[base.video_indices].reshape(frames, per_frame, 3)
    condition = target_positions.clone()
    # Solar's aligned observations use the canvas interpolation formula, which
    # differs slightly from the target's endpoint-excluded linspace.
    axes = []
    for dim in (height, width):
        ratio = dim / np.sqrt(height * width)
        axes.append(((1 - ratio) / 2 + ratio * np.arange(dim // 2, dtype=np.float64) / (dim // 2)) * 32)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    condition[..., 1:] = torch.from_numpy(grid)
    conditions = [condition.reshape(-1, 3)]
    if first_frame:
        conditions.append(condition[0])
    condition_positions = torch.cat(conditions)
    count = condition_positions.shape[0]
    return MiniMaxH3PackedSequence(
        sequence_length=base.sequence_length + count,
        position_ids=torch.cat((base.position_ids[:text], condition_positions, base.position_ids[text:])),
        token_tags=torch.cat((base.token_tags[:text], torch.zeros(count, dtype=torch.long), base.token_tags[text:])),
        text_indices=base.text_indices,
        audio_indices=base.audio_indices + count,
        video_indices=torch.cat((torch.arange(text, text + count), base.video_indices + count)),
        num_condition_video_rows=count,
    )


def layout_to_device(layout, device):
    return replace(layout, **{name: getattr(layout, name).to(device) for name in ("position_ids", "token_tags", "text_indices", "video_indices", "audio_indices")})


def merge_spans(spans):
    merged = []
    for start, end in sorted((a, b) for a, b in spans if b > a):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def causal_document(full, frames, height, width, chunk_index, window=6):
    """Select static rows, the structure window, audio and this noisy chunk.

    The CPU plan encodes query bounds, whether clean history is visible, and
    key spans. It remains a tensor input to the compiled block's custom op.
    """
    per = height * width // 4
    text = full.text_indices.numel()
    structure_start = text
    first_start = text + frames * per
    audio_start = text + full.num_condition_video_rows
    target_start = audio_start + full.audio_indices.numel()
    f0, f1 = 5 * chunk_index, min(5 * (chunk_index + 1), frames)
    static = merge_spans([(0, text), (first_start, audio_start)])
    structure = [(structure_start + 5 * c * per, structure_start + min(5 * (c + 1), frames) * per) for c in range(max(0, chunk_index - window + 1), chunk_index + 1)]
    target = (target_start + f0 * per, target_start + f1 * per)
    audio_indices = full.audio_indices.numpy()
    shift = 0.0
    if frames > 47:
        per_channel = len(audio_indices) // 2
        audio_indices = np.concatenate((audio_indices[:263], audio_indices[per_channel : per_channel + 263]))
        if chunk_index > 8:
            shift = float(full.position_ids[target[0], 0] - full.position_ids[target_start + 40 * per, 0])
    keep = np.sort(np.concatenate([*(np.arange(a, b) for a, b in [*static, *structure, target]), audio_indices]))
    where = np.full(full.sequence_length, -1, dtype=np.int64)
    where[keep] = np.arange(len(keep))

    def remap(span):
        return int(where[span[0]]), int(where[span[1] - 1]) + 1

    static_local = [remap(s) for s in static]
    structure_local = [remap(s) for s in structure]
    audio = (int(where[audio_indices[0]]), int(where[audio_indices[-1]]) + 1)
    mine = remap(target)
    pieces = [(s, static_local, False) for s in static_local]
    pieces += [(s, [*static_local, s], False) for s in structure_local]
    pieces += [(audio, [*static_local, audio], False), (mine, [*static_local, audio, *structure_local, mine], True)]
    pieces.sort()
    spans = [(span, merge_spans(keys), history) for span, keys, history in pieces]
    columns = 4 + 2 * max(len(keys) for _, keys, _ in spans)
    plan = torch.full((len(spans), columns), -1, dtype=torch.int64)
    for i, ((start, stop), keys, history) in enumerate(spans):
        plan[i, :4] = torch.tensor([start, stop, int(history), len(keys)])
        plan[i, 4 : 4 + 2 * len(keys)] = torch.tensor(keys).flatten()
    selected = {}
    for name in ("text_indices", "audio_indices", "video_indices"):
        mapped = where[getattr(full, name).numpy()]
        selected[name] = torch.from_numpy(mapped[mapped >= 0])
    positions = full.position_ids[keep].clone()
    for a, b in [*static_local, audio]:
        positions[a:b, 0] += shift
    video_global = full.video_indices.numpy()
    condition_pick = np.flatnonzero(where[video_global[: full.num_condition_video_rows]] >= 0)
    layout = MiniMaxH3PackedSequence(len(keep), positions, full.token_tags[keep], **selected, num_condition_video_rows=len(condition_pick))
    times = np.full(len(keep), 0.999, dtype=np.float32)
    times[selected["text_indices"].numpy()] = 1.0
    return layout, plan, torch.from_numpy(condition_pick), times, mine, (f0, f1), torch.from_numpy(audio_indices - audio_start), torch.from_numpy(keep)
