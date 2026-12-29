# SPDX-License-Identifier: Apache-2.0
"""Serialize MCCL transfers to avoid corrupting multi-window TurboVAE output."""

import torch
import torch.distributed as dist

from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


def _host_buffer(shape):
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


def collect_windows(local_chunks, window_count, frames, *, repeat_last_frame, rank, world_size):
    """Collect directly into a fresh CPU tensor, trimming padding before repeating the last frame."""
    if world_size > 1:
        torch_device_module.synchronize()
    if rank:
        for i, chunk in local_chunks.items():
            shape = torch.tensor(chunk.shape, dtype=torch.int64, device=chunk.device)
            dist.send(shape, dst=0, tag=i)
            dist.send(_wire_view(chunk), dst=0, tag=window_count + i)
        return None

    # Rank zero always owns window zero. Keep at most one remote window on device.
    output = _host_buffer((frames + int(repeat_last_frame), *local_chunks[0].shape[1:]))
    cursor = 0
    device = local_chunks[0].device
    shape = torch.empty(4, dtype=torch.int64, device=device) if world_size > 1 else None
    recv = None
    for i in range(window_count):
        owner = i % world_size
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
            torch_device_module.synchronize()
        take = min(frames - cursor, chunk.size(0))
        output[cursor : cursor + take].copy_(chunk[:take], non_blocking=False)
        cursor += take
        del chunk

    if cursor != frames:
        raise RuntimeError(f"TurboVAE decoded {cursor} frames, expected {frames}")
    if repeat_last_frame:
        output[-1].copy_(output[-2])
    return output


# Cap per-window latent frames on MUSA so Conv3d never crosses int32 indexing at 1080p
# (default step_size=7 decodes 9 latent = 36 RGB frames in middle windows, causing
# severe blowup + 12.7 GiB VRAM spike at 1920x1088 and slower 720p 30s decode).
MAX_MUSA_WINDOW_FRAMES = 4


def resolve_window_sizes(first_chunk_size: int, step_size: int) -> tuple[int, int]:
    """Clamp TurboVAE window sizes to stay within MUSA Conv3d int32 element limits."""
    return min(first_chunk_size, MAX_MUSA_WINDOW_FRAMES), min(step_size, MAX_MUSA_WINDOW_FRAMES)
