import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from safetensors import safe_open
from safetensors.torch import load_file

from lightx2v.models.video_encoders.hf.qwen_image_21.fp8_conv import FP8_DECODER_PROFILE, FP8_DECODER_PROFILE_KEY, FP8Conv2d, is_fp8_decoder_conv
from lightx2v.models.video_encoders.hf.wan.vae_2_2 import AvgDown3D, DupUp3D
from lightx2v.utils.envs import GET_DTYPE
from lightx2v_platform.base.global_var import AI_DEVICE

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_GRID_X_CACHE: dict[tuple[str, int | None], int] = {}
_NPU_UB_BUDGET_CACHE: dict[tuple[str, int | None], tuple[int, int]] = {}


def _is_plain_npu_format(x: torch.Tensor) -> bool:
    if x.device.type != "npu":
        return True
    try:
        import torch_npu

        return int(torch_npu.get_npu_format(x)) in _PLAIN_NPU_FORMATS
    except Exception:
        return False


def _max_grid_x(device: torch.device) -> int:
    key = (device.type, device.index)
    cached = _MAX_GRID_X_CACHE.get(key)
    if cached is not None:
        return cached
    if device.type == "npu":
        cap = 65535
    else:
        try:
            cap = int(torch.cuda.get_device_properties(device).max_grid_size[0])
        except Exception:
            cap = 65535
    _MAX_GRID_X_CACHE[key] = cap
    return cap


def _npu_tile_budget(device: torch.device) -> tuple[int, int]:
    """Return (one_pass_elem_budget, tiled_c_block_p) sized for Ascend A2 vs A5 UB."""
    key = (device.type, device.index)
    cached = _NPU_UB_BUDGET_CACHE.get(key)
    if cached is not None:
        return cached
    name = ""
    try:
        name = str(torch.npu.get_device_name(device))
    except Exception:
        pass
    # Ascend 950 (A5) provides larger UB where 32K elements (BP=64 at C=144/288)
    # peaks bandwidth; Ascend 910B (A2) has 192 KB UB so keep tiles <= 8K elements
    # with BP >= 16 (32-byte aligned inner dim).
    budget = (32768, 32) if "950" in name else (8192, 16)
    _NPU_UB_BUDGET_CACHE[key] = budget
    return budget


if _HAS_TRITON:

    @triton.jit
    def _image_rmsnorm_nchw_kernel(
        x_ptr,
        g_ptr,
        y_ptr,
        pixels,
        p_offset,
        batch_stride,
        c_stride,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
        SCALE: tl.constexpr,
        ACT_SILU: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pixels64 = zero64 + pixels
        p_offset64 = zero64 + p_offset
        batch_stride64 = zero64 + batch_stride
        c_stride64 = zero64 + c_stride
        pid_p = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        offs_p = p_offset64 + pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        mask_p = offs_p < pixels64
        offs_c = tl.arange(0, BLOCK_C).to(tl.int64)
        mask_c = offs_c < C
        ptrs = pid_b * batch_stride64 + offs_c[:, None] * c_stride64 + offs_p[None, :]
        mask = mask_c[:, None] & mask_p[None, :]
        x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=0)
        inv_norm = tl.rsqrt(tl.maximum(sum_sq, 1e-24)) * SCALE
        g = tl.load(g_ptr + offs_c, mask=mask_c, other=1.0).to(tl.float32)
        out = x * inv_norm[None, :] * g[:, None]
        if ACT_SILU:
            out = out * tl.sigmoid(out)
        tl.store(y_ptr + ptrs, out.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _image_rmsnorm_nchw_tiled_c_kernel(
        x_ptr,
        g_ptr,
        y_ptr,
        pixels,
        p_offset,
        batch_stride,
        c_stride,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
        SCALE: tl.constexpr,
        ACT_SILU: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pixels64 = zero64 + pixels
        p_offset64 = zero64 + p_offset
        batch_stride64 = zero64 + batch_stride
        c_stride64 = zero64 + c_stride
        pid_p = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        offs_p = p_offset64 + pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        mask_p = offs_p < pixels64
        base = pid_b * batch_stride64 + offs_p[None, :]

        sum_sq = tl.zeros((BLOCK_P,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            mask_c = offs_c < C
            ptrs = base + offs_c[:, None] * c_stride64
            mask = mask_c[:, None] & mask_p[None, :]
            x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            sum_sq += tl.sum(x * x, axis=0)

        inv_norm = tl.rsqrt(tl.maximum(sum_sq, 1e-24)) * SCALE
        for c0 in range(0, C, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            mask_c = offs_c < C
            ptrs = base + offs_c[:, None] * c_stride64
            mask = mask_c[:, None] & mask_p[None, :]
            x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + offs_c, mask=mask_c, other=1.0).to(tl.float32)
            out = x * inv_norm[None, :] * g[:, None]
            if ACT_SILU:
                out = out * tl.sigmoid(out)
            tl.store(y_ptr + ptrs, out.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _image_rmsnorm_nhwc_kernel(
        x_ptr,
        g_ptr,
        y_ptr,
        num_rows,
        row_offset,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
        SCALE: tl.constexpr,
        ACT_SILU: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        num_rows64 = zero64 + num_rows
        row_offset64 = zero64 + row_offset
        c64 = zero64 + C
        pid_r = tl.program_id(0).to(tl.int64)
        offs_r = row_offset64 + pid_r * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        mask_r = offs_r < num_rows64
        offs_c = tl.arange(0, BLOCK_C).to(tl.int64)
        mask_c = offs_c < C
        ptrs = offs_r[:, None] * c64 + offs_c[None, :]
        mask = mask_r[:, None] & mask_c[None, :]
        x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=1)
        inv_norm = tl.rsqrt(tl.maximum(sum_sq, 1e-24)) * SCALE
        g = tl.load(g_ptr + offs_c, mask=mask_c, other=1.0).to(tl.float32)
        out = x * inv_norm[:, None] * g[None, :]
        if ACT_SILU:
            out = out * tl.sigmoid(out)
        tl.store(y_ptr + ptrs, out.to(y_ptr.dtype.element_ty), mask=mask)


def _try_triton_image_rmsnorm(x: torch.Tensor, gamma: torch.Tensor, scale: float, act_silu: bool) -> torch.Tensor | None:
    if (
        not _HAS_TRITON
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.device.type not in ("cuda", "npu")
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or x.ndim not in (4, 5)
        or x.numel() == 0
    ):
        return None
    b, c = x.shape[0], x.shape[1]
    expected_gamma_shape = (c,) + (1,) * (x.ndim - 2)
    if c <= 0 or c > 2048 or gamma.device != x.device or gamma.dtype != x.dtype or gamma.shape != expected_gamma_shape or not gamma.is_contiguous():
        return None
    if not _is_plain_npu_format(x) or not _is_plain_npu_format(gamma):
        return None

    gamma_flat = gamma.view(-1)
    max_gx = _max_grid_x(x.device)

    if x.is_contiguous():
        if b > 65535:
            return None
        max_gx_eff = max_gx // b if x.device.type == "npu" else max_gx
        if max_gx_eff <= 0:
            return None
        pixels = x.numel() // (b * c)
        use_tiled_c = x.device.type == "npu" and c > 512
        if use_tiled_c:
            block_c = 256
            _, block_p = _npu_tile_budget(x.device)
            kernel = _image_rmsnorm_nchw_tiled_c_kernel
        else:
            block_c = triton.next_power_of_2(c)
            if x.device.type == "npu":
                budget, _ = _npu_tile_budget(x.device)
                block_p = min(max(16, budget // block_c), 64)
            else:
                block_p = min(max(1, 8192 // block_c), 128)
            kernel = _image_rmsnorm_nchw_kernel
        y = torch.empty_like(x)
        max_pixels = max_gx_eff * block_p
        for p_start in range(0, pixels, max_pixels):
            chunk_p = min(max_pixels, pixels - p_start)
            grid = (triton.cdiv(chunk_p, block_p), b)
            kernel[grid](
                x,
                gamma_flat,
                y,
                pixels,
                p_start,
                c * pixels,
                pixels,
                C=c,
                BLOCK_C=block_c,
                BLOCK_P=block_p,
                SCALE=scale,
                ACT_SILU=act_silu,
            )
        return y

    is_nhwc = (x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last)) or (x.ndim == 5 and x.shape[2] == 1 and x.is_contiguous(memory_format=torch.channels_last_3d))
    if is_nhwc:
        block_c = triton.next_power_of_2(c)
        num_rows = x.numel() // c
        block_p = min(max(1, 8192 // block_c), 32)
        y = torch.empty_like(x)
        max_rows = max_gx * block_p
        for row_start in range(0, num_rows, max_rows):
            chunk_r = min(max_rows, num_rows - row_start)
            grid = (triton.cdiv(chunk_r, block_p),)
            _image_rmsnorm_nhwc_kernel[grid](
                x,
                gamma_flat,
                y,
                num_rows,
                row_start,
                C=c,
                BLOCK_C=block_c,
                BLOCK_P=block_p,
                SCALE=scale,
                ACT_SILU=act_silu,
            )
        return y

    return None


def _add_residual(h: torch.Tensor, shortcut: torch.Tensor, orig_x: torch.Tensor | None = None) -> torch.Tensor:
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and h.dtype == shortcut.dtype and h.shape == shortcut.shape and (orig_x is None or h is not orig_x):
        return h.add_(shortcut)
    return h + shortcut


def _tiled_forward(x, forward, tile_size, halo, input_scale=1, output_scale=1):
    """Run local spatial layers on overlapping tiles and copy their valid cores.

    Coordinates are aligned to ``input_scale``; ``output_scale`` expresses
    the corresponding output spacing. Global attention stays outside this loop.
    """
    height, width = x.shape[-2:]
    if height <= tile_size and width <= tile_size:
        return forward(x)

    def output_position(position):
        return position // input_scale * output_scale

    rows, columns = (height + tile_size - 1) // tile_size, (width + tile_size - 1) // tile_size
    core_h = ((height // input_scale + rows - 1) // rows) * input_scale
    core_w = ((width // input_scale + columns - 1) // columns) * input_scale
    window_h, window_w = min(height, core_h + 2 * halo), min(width, core_w + 2 * halo)
    event_factory = getattr(getattr(torch, x.device.type), "Event", None)
    event = event_factory() if event_factory is not None else None
    if event is not None:
        event.record()
    result = None
    for top in range(0, height, core_h):
        bottom = min(top + core_h, height)
        for left in range(0, width, core_w):
            right = min(left + core_w, width)
            # Slide equally sized windows inside the image. This keeps real
            # image-edge padding and lets all tiles reuse backend workspaces.
            begin_h = min(max(0, top - halo), height - window_h)
            begin_w = min(max(0, left - halo), width - window_w)
            end_h, end_w = begin_h + window_h, begin_w + window_w
            tile = forward(x[..., begin_h:end_h, begin_w:end_w])
            if result is None:
                layout = torch.channels_last_3d if tile.is_contiguous(memory_format=torch.channels_last_3d) else torch.contiguous_format
                shape = (*tile.shape[:-2], output_position(height), output_position(width))
                result = torch.empty(shape, dtype=tile.dtype, device=tile.device, memory_format=layout)
            offset_h, offset_w = output_position(top - begin_h), output_position(left - begin_w)
            valid_h, valid_w = output_position(bottom - top), output_position(right - left)
            out_top, out_bottom = output_position(top), output_position(bottom)
            out_left, out_right = output_position(left), output_position(right)
            result[..., out_top:out_bottom, out_left:out_right].copy_(tile[..., offset_h : offset_h + valid_h, offset_w : offset_w + valid_w])
            del tile
            # Finish this tile before allocating the next one, so in-flight
            # commands cannot retain multiple tiles' temporary buffers.
            if event is not None:
                event.record()
                event.synchronize()
    return result


class ImageConv(FP8Conv2d):
    @torch.no_grad()
    def forward(self, x):
        return super().forward(x.squeeze(2)).unsqueeze(2)


class ImageRMSNorm(nn.Module):
    def __init__(self, channels, images=False):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones((channels,) + ((1, 1) if images else (1, 1, 1))))
        self.scale = channels**0.5

    @torch.no_grad()
    def forward(self, x, act_silu: bool = False):
        fused = _try_triton_image_rmsnorm(x, self.gamma, self.scale, act_silu)
        if fused is not None:
            return fused
        if x.dtype not in (torch.float16, torch.bfloat16) or self.gamma.dtype != x.dtype:
            out = F.normalize(x.float(), dim=1).to(x.dtype) * self.scale * self.gamma
        else:
            # Low-precision inputs give us a private FP32 buffer to reuse.
            value = x.float()
            norm = value.norm(2, dim=1, keepdim=True).clamp_min_(1e-12)
            out = value.div_(norm).to(x.dtype).mul_(self.scale).mul_(self.gamma)
        if act_silu:
            return F.silu(out, inplace=not torch.is_grad_enabled() and not torch.compiler.is_compiling())
        return out


class ImageAvgDown3D(AvgDown3D):
    @torch.no_grad()
    def forward(self, x):
        # Express temporal padding as 4D channel padding. MPSGraph's 5D
        # constant padding can corrupt large spatial tensors (PyTorch #194922).
        batch, channels, frames, height, width = x.shape
        padding = (self.factor_t - frames % self.factor_t) % self.factor_t
        if padding:
            x = F.pad(x.reshape(batch * channels, frames, height, width), (0, 0, 0, 0, padding, 0))
            x = x.reshape(batch, channels, frames + padding, height, width)
        return super().forward(x)


class ImageDupUp3D(DupUp3D):
    @torch.no_grad()
    def forward(self, x, first_chunk=False):
        if not first_chunk or x.shape[2] != 1 or self.in_channels % self.out_channels:
            return super().forward(x, first_chunk=first_chunk)
        # Write only the retained frame, without expanded temporal buffers.
        batch, _, _, height, width = x.shape
        factor = self.factor_s
        step = self.in_channels // self.out_channels
        output = x.new_empty((batch, self.out_channels, 1, height * factor, width * factor))
        for row in range(factor):
            for column in range(factor):
                offset = ((self.factor_t - 1) * factor * factor + row * factor + column) // self.repeats
                output[..., row::factor, column::factor].copy_(x[:, offset::step])
        return output


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.norm1 = ImageRMSNorm(in_dim)
        self.conv1 = ImageConv(in_dim, out_dim, 3, padding=1)
        self.norm2 = ImageRMSNorm(out_dim)
        self.conv2 = ImageConv(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = ImageConv(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    @torch.no_grad()
    def forward(self, x):
        h = self.norm1(x, act_silu=True)
        h = self.conv1(h)
        h = self.norm2(h, act_silu=True)
        h = self.conv2(h)
        return _add_residual(h, self.conv_shortcut(x), orig_x=x)


class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = ImageRMSNorm(dim, images=True)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    @torch.no_grad()
    def forward(self, x):
        b, c, _, h, w = x.shape
        value = x.permute(0, 2, 1, 3, 4).reshape(b, c, h, w)
        qkv = self.to_qkv(self.norm(value)).reshape(b, 1, 3 * c, -1).permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, -1)
        value = F.scaled_dot_product_attention(q, k, v).squeeze(1).transpose(1, 2).reshape(b, c, h, w)
        return _add_residual(self.proj(value).unsqueeze(2), x, orig_x=x)


class MidBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.resnets = nn.ModuleList([ResidualBlock(dim, dim), ResidualBlock(dim, dim)])
        self.attentions = nn.ModuleList([AttentionBlock(dim)])

    @torch.no_grad()
    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Upsample(nn.Module):
    @torch.no_grad()
    def forward(self, x):
        if x.device.type == "cuda" and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return F.interpolate(x, scale_factor=2, mode="nearest-exact")
        if x.device.type == "npu" and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and x.ndim == 4:
            b, c, h, w = x.shape
            return x.unsqueeze(-1).unsqueeze(-3).expand(b, c, h, 2, w, 2).reshape(b, c, h * 2, w * 2)
        return F.interpolate(x.float(), scale_factor=2, mode="nearest-exact").to(x.dtype)


class Resample(nn.Module):
    def __init__(self, dim, up, temporal):
        super().__init__()
        if up:
            self.resample = nn.Sequential(Upsample(), FP8Conv2d(dim, dim, 3, padding=1))
        else:
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), FP8Conv2d(dim, dim, 3, stride=2))
        if temporal:
            self.time_conv = ImageConv(dim, dim * 2 if up else dim, 1)

    @torch.no_grad()
    def forward(self, x):
        b, c, _, h, w = x.shape
        # Keep the reference's frame folding, including singleton-axis strides:
        # these affect memory-format selection in BF16 convolution kernels.
        x = self.resample(x.permute(0, 2, 1, 3, 4).reshape(b, c, h, w))
        return x.view(b, 1, x.shape[1], x.shape[2], x.shape[3]).permute(0, 2, 1, 3, 4)


class DownBlock(nn.Module):
    def __init__(self, in_dim, out_dim, count, down, temporal, shortcut_cls=AvgDown3D):
        super().__init__()
        self.resnets = nn.ModuleList([ResidualBlock(in_dim if i == 0 else out_dim, out_dim) for i in range(count)])
        self.downsampler = Resample(out_dim, False, temporal) if down else None
        self.avg_shortcut = shortcut_cls(in_dim, out_dim, 2 if temporal else 1, 2 if down else 1)

    @torch.no_grad()
    def forward(self, x):
        h = x
        for block in self.resnets:
            h = block(h)
        if self.downsampler is not None:
            h = self.downsampler(h)
        return _add_residual(h, self.avg_shortcut(x), orig_x=x)


class UpBlock(nn.Module):
    def __init__(self, in_dim, out_dim, count, up, temporal):
        super().__init__()
        self.resnets = nn.ModuleList([ResidualBlock(in_dim if i == 0 else out_dim, out_dim) for i in range(count + 1)])
        self.upsampler = Resample(out_dim, True, temporal) if up else None
        self.avg_shortcut = ImageDupUp3D(in_dim, out_dim, 2 if temporal else 1, 2) if up else None

    @torch.no_grad()
    def forward(self, x):
        h = x
        for block in self.resnets:
            h = block(h)
        if self.upsampler is not None:
            h = self.upsampler(h)
            h = _add_residual(h, self.avg_shortcut(x, first_chunk=True), orig_x=x)
        return h


class Encoder(nn.Module):
    def __init__(self, config, shortcut_cls=AvgDown3D):
        super().__init__()
        dims = [config["base_dim"] * m for m in [1] + config["dim_mult"]]
        self.conv_in = ImageConv(config["in_channels"], dims[0], 3, padding=1)
        self.down_blocks = nn.ModuleList(
            DownBlock(a, b, config["num_res_blocks"], i < len(dims) - 2, config["temperal_downsample"][i] if i < len(dims) - 2 else False, shortcut_cls)
            for i, (a, b) in enumerate(zip(dims[:-1], dims[1:]))
        )
        self.mid_block = MidBlock(dims[-1])
        self.norm_out = ImageRMSNorm(dims[-1])
        self.conv_out = ImageConv(dims[-1], config["z_dim"] * 2, 3, padding=1)

    def spatial_halo(self):
        # Conv-in and residual convolutions pad symmetrically; downsamplers
        # pad only on the right/bottom, so their receptive field is asymmetric.
        left = right = 1
        stride = 1
        for block in self.down_blocks:
            left += 2 * len(block.resnets) * stride
            right += 2 * len(block.resnets) * stride
            if block.downsampler is not None:
                right += 2 * stride
                stride *= 2
        return (max(left, right) + stride - 1) // stride * stride

    def forward_down(self, x):
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        return x

    def forward_mid(self, x):
        x = self.mid_block(x)
        x = self.norm_out(x, act_silu=True)
        return self.conv_out(x)

    @torch.no_grad()
    def forward(self, x):
        return self.forward_mid(self.forward_down(x))


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        mult = config["dim_mult"]
        dims = [config["decoder_base_dim"] * m for m in [mult[-1]] + mult[::-1]]
        temporal = config["temperal_downsample"][::-1]
        self.conv_in = ImageConv(config["z_dim"], dims[0], 3, padding=1)
        self.mid_block = MidBlock(dims[0])
        self.up_blocks = nn.ModuleList(UpBlock(a, b, config["num_res_blocks"], i < len(dims) - 2, temporal[i] if i < len(dims) - 2 else False) for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])))
        self.norm_out = ImageRMSNorm(dims[-1])
        self.conv_out = ImageConv(dims[-1], config["out_channels"], 3, padding=1)

    def spatial_halo(self):
        """Latent-space context required by the local upsampling path."""
        radius = 1  # Final 3x3 convolution.
        for block in reversed(self.up_blocks):
            if block.upsampler is not None:
                # Reverse the 3x3 convolution and nearest-neighbor doubling.
                radius = (radius + 2) // 2
            radius += 2 * len(block.resnets)
        return radius

    def forward_up(self, x):
        for block in self.up_blocks:
            x = block(x)
        x = self.norm_out(x, act_silu=True)
        return self.conv_out(x)

    def forward_mid(self, x):
        return self.mid_block(self.conv_in(x))

    @torch.no_grad()
    def forward(self, x):
        return self.forward_up(self.forward_mid(x))


class QwenImage21VAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        path = Path(config["model_path"]) / "vae"
        self.vae_encode_parallel = config.get("vae_encode_parallel", False)
        self.vae_decode_parallel = config.get("vae_decode_parallel", False)
        self.vae_decode_parallel_mode = config.get("vae_decode_parallel_mode", "full")
        if self.vae_decode_parallel_mode not in ("post_mid", "full"):
            raise ValueError(f"vae_decode_parallel_mode must be 'post_mid' or 'full', got {self.vae_decode_parallel_mode!r}")
        self.config = json.loads((path / "config.json").read_text())
        cfg = self.config
        if not cfg["is_residual"] or cfg.get("patch_size") is not None or cfg["attn_scales"]:
            raise ValueError("Expected the released residual, unpatched Qwen-Image-2.1 image VAE")
        self.scale_factor = config["vae_scale_factor"]
        self.use_tiling_vae = config.get("use_tiling_vae", False)
        self.vae_tile_size = config.get("vae_tile_size", 1024)
        if self.use_tiling_vae:
            if not isinstance(self.vae_tile_size, int) or isinstance(self.vae_tile_size, bool) or self.vae_tile_size <= 0 or self.vae_tile_size % self.scale_factor:
                raise ValueError(f"vae_tile_size must be a positive integer divisible by vae_scale_factor ({self.scale_factor})")
        with torch.device("meta"):
            self.encoder = Encoder(cfg, shortcut_cls=ImageAvgDown3D if self.use_tiling_vae else AvgDown3D)
            self.decoder = Decoder(cfg)
            self.quant_conv = ImageConv(cfg["z_dim"] * 2, cfg["z_dim"] * 2, 1)
            self.post_quant_conv = ImageConv(cfg["z_dim"], cfg["z_dim"], 1)
        conv_mode = config.get("vae_decoder_conv_mode", "torch")
        if conv_mode not in ("torch", "cutlass_fp8_f16_accum"):
            raise ValueError(f"Unsupported vae_decoder_conv_mode: {conv_mode!r}")
        quantized_ckpt = config.get("vae_quantized_ckpt")
        if (conv_mode != "torch") != bool(quantized_ckpt):
            raise ValueError("FP8 VAE requires both vae_decoder_conv_mode='cutlass_fp8_f16_accum' and vae_quantized_ckpt")
        if self.use_tiling_vae and quantized_ckpt:
            raise ValueError("VAE tiling requires unquantized VAE weights; FP8 activation scales depend on tile contents")
        if quantized_ckpt:
            state = self._load_fp8_state(quantized_ckpt)
        else:
            state = {}
            for shard in sorted(path.glob("*.safetensors")):
                state.update(load_file(shard))
        self.load_state_dict(state, strict=True, assign=True)
        # FP8 weights and FP32 scales must retain their checkpoint dtypes.
        if quantized_ckpt:
            self.to(device=AI_DEVICE)
        else:
            self.to(dtype=GET_DTYPE(), device=AI_DEVICE)
        latent_dtype = torch.float32 if config.get("latent_dtype", None) == "fp32" else GET_DTYPE()
        self.register_buffer("latents_mean", torch.tensor(cfg["latents_mean"], dtype=latent_dtype, device=AI_DEVICE).reshape(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("latents_std", torch.tensor(cfg["latents_std"], dtype=latent_dtype, device=AI_DEVICE).reshape(1, -1, 1, 1, 1), persistent=False)
        self.eval().requires_grad_(False)
        if config.get("vae_use_compile", False):
            logger.info("[Compile] Using torch.compile for Qwen-Image-2.1 VAE")
            # These boundaries are shared by serial and spatial-parallel paths;
            # collectives stay outside the compiled compute regions.
            self.encoder.forward_down = torch.compile(self.encoder.forward_down, dynamic=None)
            self.encoder.forward_mid = torch.compile(self.encoder.forward_mid, dynamic=None)
            self.decoder.forward_mid = torch.compile(self.decoder.forward_mid, dynamic=None)
            self.decoder.forward_up = torch.compile(self.decoder.forward_up, dynamic=None)

    def _load_fp8_state(self, checkpoint_path):
        with safe_open(checkpoint_path, framework="pt", device="cpu") as checkpoint:
            if (checkpoint.metadata() or {}).get(FP8_DECODER_PROFILE_KEY) != FP8_DECODER_PROFILE:
                raise ValueError("VAE checkpoint does not have the mixed FP8-F16 qmax21 decoder profile")
            state = {key: checkpoint.get_tensor(key) for key in checkpoint.keys()}
        fp8_weights = set()
        scales = set()
        for name, module in self.named_modules():
            if not isinstance(module, FP8Conv2d) or not is_fp8_decoder_conv(name, module.weight.shape):
                continue
            weight_name, scale_name = f"{name}.weight", f"{name}.weight_scale"
            weight, scale = state[weight_name], state[scale_name]
            if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32 or scale.ndim != 0 or not torch.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid FP8 VAE weight/scale: {name}")
            state[weight_name] = weight.contiguous(memory_format=torch.channels_last)
            module.register_buffer("weight_scale", torch.empty((), device="meta", dtype=torch.float32))
            fp8_weights.add(weight_name)
            scales.add(scale_name)
        if len(fp8_weights) != 32:
            raise ValueError("The mixed FP8 decoder profile requires the released Qwen-Image-2.1 VAE architecture")
        for key, tensor in state.items():
            if key not in fp8_weights | scales:
                if tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                    raise ValueError(f"Expected an unquantized VAE tensor: {key}")
                state[key] = tensor.to(GET_DTYPE())
        return state

    @torch.inference_mode()
    def encode(self, image):
        image = image.to(device=AI_DEVICE, dtype=GET_DTYPE())
        use_parallel = self.vae_encode_parallel and dist.is_initialized() and dist.get_world_size() > 1
        if use_parallel:
            moments = self._encode_dist(image)
        elif self.use_tiling_vae:
            moments = self._encode_tiled(image)
        else:
            moments = self.encoder(image)
        mean = self.quant_conv(moments).chunk(2, dim=1)[0].to(self.latents_mean.dtype)
        return ((mean - self.latents_mean) / self.latents_std).flatten(2).transpose(1, 2)

    def _encode_tiled(self, image):
        if any(size % self.scale_factor for size in image.shape[-2:]):
            raise ValueError(f"Tiled VAE encode requires image dimensions divisible by {self.scale_factor}")
        if max(image.shape[-2:]) <= self.vae_tile_size:
            return self.encoder(image)
        features = _tiled_forward(image, self.encoder.forward_down, self.vae_tile_size, self.encoder.spatial_halo(), input_scale=self.scale_factor)
        return self.encoder.forward_mid(features)

    def _decode_tiled(self, z):
        if max(z.shape[-2:]) * self.scale_factor <= self.vae_tile_size:
            return self.decoder(z)
        features = self.decoder.forward_mid(z)
        return _tiled_forward(features, self.decoder.forward_up, self.vae_tile_size // self.scale_factor, self.decoder.spatial_halo(), output_scale=self.scale_factor)

    def _encode_dist(self, image):
        """Shard local convolutions, then restore the full global attention input."""
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        ratio = self.scale_factor
        height, width = image.shape[-2:]
        if height % ratio or width % ratio:
            raise ValueError(f"Parallel VAE encode requires image dimensions divisible by {ratio}")
        grid_h, grid_w = self._get_2d_grid(height // ratio, width // ratio, world_size)
        row, column = divmod(rank, grid_w)
        chunk_h, chunk_w = height // grid_h, width // grid_w
        halo = self.encoder.spatial_halo()
        top, left = row * chunk_h, column * chunk_w
        begin_h, begin_w = max(0, top - halo), max(0, left - halo)
        end_h, end_w = min(height, top + chunk_h + halo), min(width, left + chunk_w + halo)
        # Preserve the input's NHWC strides and the ordinary convolution path.
        features = self.encoder.forward_down(image[..., begin_h:end_h, begin_w:end_w])
        offset_h, offset_w = (top - begin_h) // ratio, (left - begin_w) // ratio
        piece = features[..., offset_h : offset_h + chunk_h // ratio, offset_w : offset_w + chunk_w // ratio].contiguous()
        pieces = [torch.empty_like(piece) for _ in range(world_size)]
        dist.all_gather(pieces, piece)
        rows = [torch.cat(pieces[i * grid_w : (i + 1) * grid_w], dim=-1) for i in range(grid_h)]
        full = torch.cat(rows, dim=-2)
        if features.is_contiguous(memory_format=torch.channels_last_3d):
            full = full.contiguous(memory_format=torch.channels_last_3d)
        return self.encoder.forward_mid(full)

    @staticmethod
    def _get_2d_grid(total_h, total_w, world_size):
        best_h = best_w = None
        min_aspect_diff = float("inf")
        for grid_h in range(1, world_size + 1):
            if world_size % grid_h == 0:
                grid_w = world_size // grid_h
                if total_h % grid_h == 0 and total_w % grid_w == 0:
                    aspect_diff = abs(total_h / grid_h - total_w / grid_w)
                    if aspect_diff < min_aspect_diff:
                        min_aspect_diff = aspect_diff
                        best_h, best_w = grid_h, grid_w
        if best_h is None:
            raise ValueError(f"Cannot split latent grid {total_h}x{total_w} evenly across {world_size} ranks")
        return best_h, best_w

    def _decode_dist(self, z):
        """Decode overlapping spatial shards using the configured cut point."""
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        total_h, total_w = z.shape[-2:]
        grid_h, grid_w = self._get_2d_grid(total_h, total_w, world_size)
        rank_h, rank_w = divmod(rank, grid_w)
        chunk_h, chunk_w = total_h // grid_h, total_w // grid_w
        # A two-latent halo is the measured accuracy/performance tradeoff. It does
        # not cover the full upsampling receptive field, so distributed decode is
        # numerically close to, but not bitwise identical to, serial decode.
        padding = 2

        if rank_h == 0:
            h_start, h_end = 0, chunk_h + 2 * padding
        elif rank_h == grid_h - 1:
            h_start, h_end = total_h - chunk_h - 2 * padding, total_h
        else:
            h_start, h_end = rank_h * chunk_h - padding, (rank_h + 1) * chunk_h + padding
        if rank_w == 0:
            w_start, w_end = 0, chunk_w + 2 * padding
        elif rank_w == grid_w - 1:
            w_start, w_end = total_w - chunk_w - 2 * padding, total_w
        else:
            w_start, w_end = rank_w * chunk_w - padding, (rank_w + 1) * chunk_w + padding

        # Keep halo coordinates inside the image, including when the shard
        # is smaller than its halo. Crop relative to the actual shard origin.
        h_start, h_end = max(0, h_start), min(total_h, h_end)
        w_start, w_end = max(0, w_start), min(total_w, w_end)

        if self.vae_decode_parallel_mode == "post_mid":
            # Preserve the decoder's global low-resolution attention exactly,
            # then parallelize the substantially more expensive upsampling path.
            z = self.decoder.forward_mid(z)
            shard = z[:, :, :, h_start:h_end, w_start:w_end].contiguous()
            decoded = self.decoder.forward_up(shard)
        else:
            # Maximize the parallel fraction by sharding the complete decoder.
            # The mid-block attention is local to each overlapping shard, so this
            # mode is faster in principle but less numerically faithful.
            shard = z[:, :, :, h_start:h_end, w_start:w_end].contiguous()
            decoded = self.decoder(shard)
        ratio = self.scale_factor
        dh_start = (rank_h * chunk_h - h_start) * ratio
        dh_end = dh_start + chunk_h * ratio
        dw_start = (rank_w * chunk_w - w_start) * ratio
        dw_end = dw_start + chunk_w * ratio
        piece = decoded[:, :, :, dh_start:dh_end, dw_start:dw_end].contiguous()

        pieces = [torch.empty_like(piece) for _ in range(world_size)]
        dist.all_gather(pieces, piece)
        rows = [torch.cat(pieces[row * grid_w : (row + 1) * grid_w], dim=-1) for row in range(grid_h)]
        return torch.cat(rows, dim=-2)

    @torch.inference_mode()
    def decode(self, latents, size):
        h, w = size
        z = latents.transpose(1, 2).reshape(1, self.config["z_dim"], 1, h // self.scale_factor, w // self.scale_factor).to(self.latents_mean.dtype)
        z = self.post_quant_conv((z * self.latents_std + self.latents_mean).to(GET_DTYPE()))
        use_parallel = self.vae_decode_parallel and dist.is_initialized() and dist.get_world_size() > 1
        if use_parallel:
            decoded = self._decode_dist(z)
        elif self.use_tiling_vae:
            decoded = self._decode_tiled(z)
        else:
            decoded = self.decoder(z)
        return decoded.clamp(-1, 1)[:, :, 0]
