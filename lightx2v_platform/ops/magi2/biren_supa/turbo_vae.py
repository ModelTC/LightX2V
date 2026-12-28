# SPDX-License-Identifier: Apache-2.0
"""BR166M TurboVAE layouts and window collection over SCCL."""

import torch
import torch.distributed as dist
from einops import rearrange

from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


def pad_time_replicate(x, kernel_t):
    pad = (kernel_t - 1) // 2
    if pad == 0:
        return x
    t = x.shape[2]
    idx = torch.tensor([0] * pad + list(range(t)) + [t - 1] * pad, device=x.device, dtype=torch.long)
    x_t = x.transpose(0, 2).contiguous()
    return x_t.index_select(0, idx).transpose(0, 2).contiguous()


def rms_norm_channels(x, eps):
    n, c, t, h, w = x.shape
    # Put the sharded time axis first before reducing over contiguous channels.
    x_t = x.transpose(0, 2).contiguous()
    xf = x_t.view(t, c, n * h * w).transpose(1, 2).contiguous().float()
    norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_t = norm.to(x.dtype).transpose(1, 2).contiguous().view(t, c, n, h, w)
    return y_t.transpose(0, 2).contiguous()


def unpatchify(x, patch_size):
    if patch_size == 1:
        return x
    if x.ndim == 4:
        return rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size)
    b, crq, f, h, w = x.shape
    c = crq // (patch_size * patch_size)
    t = x.transpose(1, 2).contiguous().view(b * f * c, patch_size, patch_size, h * w)
    t = t.transpose(1, 2).contiguous().view(b * f, crq, h, w)
    y = torch.nn.functional.pixel_shuffle(t, patch_size)
    return y.view(b, f, c, h * patch_size, w * patch_size).transpose(1, 2).contiguous()


def upsample_one(layer, x, *, is_first_chunk):
    if layer.temporal:
        tc = layer.time_conv(x)
        _, nc, t, h, w = tc.shape
        c = nc // 2
        x_t = tc[0].view(2, c, t, h, w).permute(2, 0, 1, 3, 4).contiguous().view(t * 2, c, h, w)
        if is_first_chunk:
            idx = torch.arange(1, t * 2, device=x.device, dtype=torch.long)
            x_t = x_t.index_select(0, idx).contiguous()
    else:
        x_t = x[0].transpose(0, 1).contiguous()
    return layer.resample(x_t).transpose(0, 1).contiguous().unsqueeze(0)


def _prepare_latents(vae, grid_5d, param):
    # On SUPA, 5D broadcast and padding corrupt the top four latent rows (64 output pixels).
    return vae._unnormalize(grid_5d.detach().cpu().float())


def _decode_window(vae, z, param, spec):
    start, stop, is_first, tl, tr = spec
    z_win = z[:, :, start:stop].contiguous().to(device=param.device, dtype=param.dtype)
    out = vae._call_decoder(z_win, is_first_chunk=is_first)
    out_cpu = out.transpose(0, 2).contiguous().cpu().transpose(0, 2)
    return out_cpu[:, :, tl:tr]


def collect_host_windows(local_chunks, specs, frames, *, device, latent_hw, ratio, repeat_last_frame, rank, world_size):
    """Stream CPU windows via int32 broadcasts. SCCL P2P fails on long clips."""
    if local_chunks:
        height, width = next(iter(local_chunks.values())).shape[1:3]
    else:
        # Idle ranks still participate in broadcasts when windows < world_size.
        height, width = (dim * 16 for dim in latent_hw)
    output = torch.empty((frames + int(repeat_last_frame), height, width, 3), device="cpu", dtype=torch.uint8) if rank == 0 else None
    cursor = 0
    staging = None
    for i, (start, stop, first, tl, tr) in enumerate(specs):
        owner = i % world_size
        if owner == 0:
            if rank:
                continue
            chunk = local_chunks.pop(i)
        else:
            # The 16x spatial upsampling guarantees four-byte-aligned RGB frames.
            raw = (stop - start - int(first)) * ratio + int(first)
            count = len(range(raw)[tl:tr])
            words = count * height * width * 3 // 4
            if staging is None or staging.numel() < words:
                staging = torch.empty(words, dtype=torch.int32, device=device)
            slot = staging[:words]
            if rank == owner:
                slot.copy_(local_chunks.pop(i).view(-1).view(torch.int32))
            dist.broadcast(slot, src=owner)
            if rank:
                continue
            torch_device_module.synchronize()
            chunk = slot.cpu().view(torch.uint8).view(count, height, width, 3)
        take = min(frames - cursor, chunk.size(0))
        output[cursor : cursor + take].copy_(chunk[:take])
        cursor += take
        del chunk
    if rank:
        return None
    if cursor != frames:
        raise RuntimeError(f"TurboVAE decoded {cursor} frames, expected {frames}")
    if repeat_last_frame:
        output[-1].copy_(output[-2])
    return output
