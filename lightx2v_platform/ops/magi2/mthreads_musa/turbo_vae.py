# SPDX-License-Identifier: Apache-2.0
"""Serialize MCCL transfers to avoid corrupting multi-window TurboVAE output."""

import torch
import torch.distributed as dist


def host_buffer(shape):
    try:
        return torch.empty(shape, dtype=torch.uint8, device="cpu", pin_memory=True)
    except RuntimeError:
        return torch.empty(shape, dtype=torch.uint8, device="cpu")


def _wire_view(chunk):
    raw = chunk.view(-1)
    if raw.numel() % 4 == 0:
        return raw.view(torch.int32)
    if raw.numel() % 2 == 0:
        return raw.view(torch.int16)
    return raw


def gather_windows(local_chunks, window_count, frames, *, repeat_last_frame, device, backend):
    """Collect directly into a fresh CPU tensor, trimming padding before repeating the last frame."""
    rank = dist.get_rank()
    world = dist.get_world_size()
    backend.synchronize()
    if rank:
        for i, chunk in local_chunks.items():
            shape = torch.tensor(chunk.shape, dtype=torch.int64, device=device)
            dist.send(shape, dst=0, tag=i)
            dist.send(_wire_view(chunk), dst=0, tag=window_count + i)
        return None

    # Rank zero always owns window zero. Keep at most one remote window on device.
    output = host_buffer((frames + int(repeat_last_frame), *local_chunks[0].shape[1:]))
    cursor = 0
    shape = torch.empty(4, dtype=torch.int64, device=device)
    recv = None
    for i in range(window_count):
        owner = i % world
        if owner == 0:
            chunk = local_chunks.pop(i)
        else:
            dist.recv(shape, src=owner, tag=i)
            dims = tuple(shape.tolist())
            count = torch.Size(dims).numel()
            if recv is None or recv.numel() < count:
                recv = torch.empty(count, dtype=torch.uint8, device=device)
            chunk = recv[:count].view(dims)
            dist.recv(_wire_view(chunk), src=owner, tag=window_count + i)
            backend.synchronize()
        take = min(frames - cursor, chunk.size(0))
        output[cursor : cursor + take].copy_(chunk[:take], non_blocking=False)
        cursor += take
        del chunk

    if cursor != frames:
        raise RuntimeError(f"TurboVAE decoded {cursor} frames, expected {frames}")
    if repeat_last_frame:
        output[-1].copy_(output[-2])
    return output


def collect_frames(chunks, frames, *, repeat_last_frame):
    """Copy a locally decoded clip to a fresh host allocation."""
    clip = torch.cat(chunks, dim=0)[:frames]
    output = host_buffer((frames + int(repeat_last_frame), *clip.shape[1:]))
    output[:frames].copy_(clip, non_blocking=False)
    if repeat_last_frame:
        output[-1].copy_(output[-2])
    return output
