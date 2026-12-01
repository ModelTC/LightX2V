# Copyright (c) Meta Platforms, Inc. and affiliates.
# See lightx2v/models/networks/vggt/LICENSE.txt.
# ViT layer portions retain the Apache-2.0 licensing of the source implementation.

import math
from typing import Dict, List, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer


def activate_pose(pred_pose_enc, trans_act="linear", quat_act="linear", fl_act="linear"):
    """Activate pose parameters with specified activation functions."""
    T = pred_pose_enc[..., :3]
    quat = pred_pose_enc[..., 3:7]
    fl = pred_pose_enc[..., 7:]
    T = base_pose_act(T, trans_act)
    quat = base_pose_act(quat, quat_act)
    fl = base_pose_act(fl, fl_act)
    pred_pose_enc = torch.cat([T, quat, fl], dim=-1)
    return pred_pose_enc


def base_pose_act(pose_enc, act_type="linear"):
    """Apply basic activation function to pose parameters."""
    if act_type == "linear":
        return pose_enc
    elif act_type == "inv_log":
        return inverse_log_transform(pose_enc)
    elif act_type == "exp":
        return torch.exp(pose_enc)
    elif act_type == "relu":
        return F.relu(pose_enc)
    else:
        raise ValueError(f"Unknown act_type: {act_type}")


def activate_head(out, activation="norm_exp", conf_activation="expp1"):
    """Process network output to extract 3D points and confidence values."""
    fmap = out.permute(0, 2, 3, 1)
    xyz = fmap[:, :, :, :-1]
    conf = fmap[:, :, :, -1]
    if activation == "norm_exp":
        d = xyz.norm(dim=-1, keepdim=True).clamp(min=1e-08)
        xyz_normed = xyz / d
        pts3d = xyz_normed * torch.expm1(d)
    elif activation == "norm":
        pts3d = xyz / xyz.norm(dim=-1, keepdim=True)
    elif activation == "exp":
        pts3d = torch.exp(xyz)
    elif activation == "relu":
        pts3d = F.relu(xyz)
    elif activation == "inv_log":
        pts3d = inverse_log_transform(xyz)
    elif activation == "xy_inv_log":
        (xy, z) = xyz.split([2, 1], dim=-1)
        z = inverse_log_transform(z)
        pts3d = torch.cat([xy * z, z], dim=-1)
    elif activation == "sigmoid":
        pts3d = torch.sigmoid(xyz)
    elif activation == "linear":
        pts3d = xyz
    else:
        raise ValueError(f"Unknown activation: {activation}")
    if conf_activation == "expp1":
        conf_out = 1 + conf.exp()
    elif conf_activation == "expp0":
        conf_out = conf.exp()
    elif conf_activation == "sigmoid":
        conf_out = torch.sigmoid(conf)
    else:
        raise ValueError(f"Unknown conf_activation: {conf_activation}")
    return (pts3d, conf_out)


def inverse_log_transform(y):
    """Apply inverse log transform: sign(y) * (exp(|y|) - 1)"""
    return torch.sign(y) * torch.expm1(torch.abs(y))


def position_grid_to_embed(pos_grid: torch.Tensor, embed_dim: int, omega_0: float = 100) -> torch.Tensor:
    """Convert 2D position grid (HxWx2) to sinusoidal embeddings (HxWxC)"""
    (H, W, grid_dim) = pos_grid.shape
    assert grid_dim == 2
    pos_flat = pos_grid.reshape(-1, grid_dim)
    emb_x = make_sincos_pos_embed(embed_dim // 2, pos_flat[:, 0], omega_0=omega_0)
    emb_y = make_sincos_pos_embed(embed_dim // 2, pos_flat[:, 1], omega_0=omega_0)
    emb = torch.cat([emb_x, emb_y], dim=-1)
    return emb.view(H, W, embed_dim)


def make_sincos_pos_embed(embed_dim: int, pos: torch.Tensor, omega_0: float = 100) -> torch.Tensor:
    """This function generates a 1D positional embedding from a given grid using sine and cosine functions."""
    assert embed_dim % 2 == 0
    device = pos.device
    omega = torch.arange(embed_dim // 2, dtype=torch.float32 if device.type == "mps" else torch.double, device=device)
    omega /= embed_dim / 2.0
    omega = 1.0 / omega_0**omega
    pos = pos.reshape(-1)
    out = torch.einsum("m,d->md", pos, omega)
    emb_sin = torch.sin(out)
    emb_cos = torch.cos(out)
    emb = torch.cat([emb_sin, emb_cos], dim=1)
    return emb.float()


def create_uv_grid(width: int, height: int, aspect_ratio: float = None, dtype: torch.dtype = None, device: torch.device = None) -> torch.Tensor:
    """Create a normalized UV grid of shape (width, height, 2)."""
    if aspect_ratio is None:
        aspect_ratio = float(width) / float(height)
    diag_factor = (aspect_ratio**2 + 1.0) ** 0.5
    span_x = aspect_ratio / diag_factor
    span_y = 1.0 / diag_factor
    left_x = -span_x * (width - 1) / width
    right_x = span_x * (width - 1) / width
    top_y = -span_y * (height - 1) / height
    bottom_y = span_y * (height - 1) / height
    x_coords = torch.linspace(left_x, right_x, steps=width, dtype=dtype, device=device)
    y_coords = torch.linspace(top_y, bottom_y, steps=height, dtype=dtype, device=device)
    (uu, vv) = torch.meshgrid(x_coords, y_coords, indexing="xy")
    uv_grid = torch.stack((uu, vv), dim=-1)
    return uv_grid


class PositionGetter:
    """Generates and caches 2D spatial positions for patches in a grid.

    This class efficiently manages the generation of spatial coordinates for patches
    in a 2D grid, caching results to avoid redundant computations.

    Attributes:
        position_cache: Dictionary storing precomputed position tensors for different
            grid dimensions.
    """

    def __init__(self):
        """Initializes the position generator with an empty cache."""
        self.position_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    def __call__(self, batch_size: int, height: int, width: int, device: torch.device) -> torch.Tensor:
        """Generates spatial positions for a batch of patches."""
        if (height, width) not in self.position_cache:
            y_coords = torch.arange(height, device=device)
            x_coords = torch.arange(width, device=device)
            positions = torch.cartesian_prod(y_coords, x_coords)
            self.position_cache[height, width] = positions
        cached_positions = self.position_cache[height, width]
        return cached_positions.view(1, height * width, 2).expand(batch_size, -1, -1).clone()


def _expand_tokens(tokens, batch, views):
    first = tokens[:, :1].expand(batch, 1, *tokens.shape[2:])
    others = tokens[:, 1:].expand(batch, views - 1, *tokens.shape[2:])
    return torch.cat((first, others), dim=1).reshape(batch * views, *tokens.shape[2:])


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Modulate the input tensor using scaling and shifting parameters."""
    return x * (1 + scale) + shift


def custom_interpolate(x: torch.Tensor, size: Tuple[int, int] = None, scale_factor: float = None, mode: str = "bilinear", align_corners: bool = True) -> torch.Tensor:
    """Custom interpolate to avoid INT_MAX issues in nn.functional.interpolate."""
    if size is None:
        size = (int(x.shape[-2] * scale_factor), int(x.shape[-1] * scale_factor))
    INT_MAX = 1610612736
    input_elements = size[0] * size[1] * x.shape[0] * x.shape[1]
    if input_elements > INT_MAX:
        chunks = torch.chunk(x, chunks=input_elements // INT_MAX + 1, dim=0)
        interpolated_chunks = [nn.functional.interpolate(chunk, size=size, mode=mode, align_corners=align_corners) for chunk in chunks]
        x = torch.cat(interpolated_chunks, dim=0)
        return x.contiguous()
    if x.device.type == "npu" and mode == "bilinear":
        # The PyTorch bilinear decomposition uses advanced indexing for its
        # four corner gathers. On Ascend that path falls back to AiCPU; use
        # index_select (NPU-native) for the same align-corners interpolation.
        in_h, in_w = x.shape[-2:]
        out_h, out_w = size

        def axis_indices(input_size, output_size):
            if align_corners:
                scale = (input_size - 1) / max(output_size - 1, 1)
                coord = torch.arange(output_size, device=x.device, dtype=torch.float32) * scale
            else:
                scale = input_size / output_size
                coord = (torch.arange(output_size, device=x.device, dtype=torch.float32) + 0.5) * scale - 0.5
                coord = coord.clamp_min(0)
            lower = coord.floor().to(torch.long)
            upper = (lower + 1).clamp_max(input_size - 1)
            weight = (coord - lower.to(coord.dtype)).to(x.dtype)
            return lower, upper, weight

        y0, y1, wy = axis_indices(in_h, out_h)
        x0, x1, wx = axis_indices(in_w, out_w)
        top = torch.index_select(x, -2, y0)
        bottom = torch.index_select(x, -2, y1)
        rows = top + (bottom - top) * wy.view(1, 1, out_h, 1)
        left = torch.index_select(rows, -1, x0)
        right = torch.index_select(rows, -1, x1)
        return left + (right - left) * wx.view(1, 1, 1, out_w)
    else:
        return nn.functional.interpolate(x, size=size, mode=mode, align_corners=align_corners)


class VGGTTransformerInfer(BaseTransformerInfer):
    """VGGT computation with explicit checkpoint-weight arguments."""

    def __init__(self):
        super().__init__()
        self.position_getter = PositionGetter()

    def _infer_blocks(self, weights, x):
        for block in weights:
            x = self.infer_block(block, x)
        return x

    def infer(self, weights, images):
        if images.ndim == 4:
            images = images.unsqueeze(0)
        (tokens, patch_start) = self.infer_aggregator(weights.aggregator, images)
        with torch.autocast(device_type=images.device.type, enabled=False):
            poses = self.infer_camera(weights.camera_head, tokens)
            (depth, depth_conf) = self.infer_dpt(weights.depth_head, tokens, images=images, patch_start_idx=patch_start)
            (points, points_conf) = self.infer_dpt(weights.point_head, tokens, images=images, patch_start_idx=patch_start)
        return {"pose_enc": poses[-1], "depth": depth, "depth_conf": depth_conf, "world_points": points, "world_points_conf": points_conf}

    def infer_aggregator(self, weights, images):
        (batch, views, channels, height, width) = images.shape
        images = ((images - weights._resnet_mean) / weights._resnet_std).view(batch * views, channels, height, width)
        patches = self.infer_vision_transformer(weights.patch_embed, images)["x_norm_patchtokens"]
        camera = _expand_tokens(weights.camera_token.tensor, batch, views)
        registers = _expand_tokens(weights.register_token.tensor, batch, views)
        tokens = torch.cat((camera, registers, patches), dim=1)
        (count, dim) = tokens.shape[1:]
        positions = self.position_getter(batch * views, height // weights.patch_size, width // weights.patch_size, images.device) + 1
        special = positions.new_zeros((batch * views, weights.patch_start_idx, 2))
        frame_positions = torch.cat((special, positions), dim=1)
        global_positions = frame_positions.view(batch, views * count, 2)
        output = []
        for index, (frame, global_block) in enumerate(zip(weights.frame_blocks, weights.global_blocks)):
            tokens = self.infer_block(frame, tokens.reshape(batch * views, count, dim), pos=frame_positions)
            frame_features = tokens.view(batch, views, count, dim)
            tokens = self.infer_block(global_block, tokens.reshape(batch, views * count, dim), pos=global_positions)
            output.append(torch.cat((frame_features, tokens.view(batch, views, count, dim)), dim=-1) if index in weights.cached_layers else None)
        return (output, weights.patch_start_idx)

    def _vision_transformer_interpolate_pos_encoding(self, weights, x, width, height):
        patches = x.shape[1] - 1
        if patches == weights.pos_embed.tensor.shape[1] - 1 and width == height:
            return weights.pos_embed.tensor
        positions = weights.pos_embed.tensor.float()
        side = int(math.sqrt(positions.shape[1] - 1))
        grid = positions[:, 1:].reshape(1, side, side, 1024).permute(0, 3, 1, 2)
        grid = nn.functional.interpolate(grid, size=(width // weights.patch_size, height // weights.patch_size), mode="bicubic", antialias=True)
        grid = grid.permute(0, 2, 3, 1).reshape(1, -1, 1024)
        return torch.cat((positions[:, :1], grid), dim=1).to(x.dtype)

    def infer_vision_transformer(self, weights, images):
        (_, _, width, height) = images.shape
        tokens = self.infer_patch_embed(weights.patch_embed, images)
        tokens = torch.cat((weights.cls_token.tensor.expand(images.shape[0], -1, -1), tokens), dim=1)
        tokens = tokens + self._vision_transformer_interpolate_pos_encoding(weights, tokens, width, height)
        tokens = torch.cat((tokens[:, :1], weights.register_tokens.tensor.expand(images.shape[0], -1, -1), tokens[:, 1:]), dim=1)
        for block in weights.blocks:
            tokens = self.infer_block(block, tokens)
        return {"x_norm_patchtokens": weights.norm.apply(tokens)[:, 5:]}

    def infer_patch_embed(self, weights, x: Tensor) -> Tensor:
        (_, _, H, W) = x.shape
        (patch_H, patch_W) = weights.patch_size
        assert H % patch_H == 0, f"Input image height {H} is not a multiple of patch height {patch_H}"
        assert W % patch_W == 0, f"Input image width {W} is not a multiple of patch width: {patch_W}"
        x = weights.proj.apply(x)
        (H, W) = (x.size(2), x.size(3))
        x = x.flatten(2).transpose(1, 2)
        if not weights.flatten_embedding:
            x = x.reshape(-1, H, W, weights.embed_dim)
        return x

    def infer_block(self, weights, x, pos=None):
        x = x + self.infer_layer_scale(weights.ls1, self.infer_attention(weights.attn, weights.norm1.apply(x), pos=pos))
        return x + self.infer_layer_scale(weights.ls2, self.infer_mlp(weights.mlp, weights.norm2.apply(x)))

    def infer_linear(self, weights, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1]).to(weights.weight.dtype).contiguous()
        return weights.apply(x).reshape(*shape[:-1], weights.weight.shape[1])

    def infer_attention(self, weights, x, pos=None):
        (batch, tokens, channels) = x.shape
        qkv = self.infer_linear(weights.qkv, x).reshape(batch, tokens, 3, weights.num_heads, weights.head_dim).permute(2, 0, 3, 1, 4)
        (q, k, v) = qkv.unbind(0)
        if weights.q_norm is not None:
            # Upstream autocast runs Q/K LayerNorm and RoPE in FP32.
            (q, k) = (weights.q_norm.apply(q.float()), weights.k_norm.apply(k.float()))
        if weights.rope is not None:
            (q, k) = (self.infer_rope(weights.rope, q, pos), self.infer_rope(weights.rope, k, pos))
        q, k, v = (value.to(v.dtype).transpose(1, 2).contiguous() for value in (q, k, v))
        out = weights.attention.apply(q, k, v).reshape(batch, tokens, channels)
        return self.infer_linear(weights.proj, out)

    def infer_mlp(self, weights, x: Tensor) -> Tensor:
        x = self.infer_linear(weights.fc1, x)
        x = weights.act(x)
        x = self.infer_linear(weights.fc2, x)
        return x

    def infer_layer_scale(self, weights, x: Tensor) -> Tensor:
        if weights is None:
            return x
        return x.mul_(weights.gamma.tensor) if weights.inplace else x * weights.gamma.tensor

    def _rope_compute_frequency_components(self, weights, dim: int, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes frequency components for rotary embeddings."""
        cache_key = (dim, seq_len, device, dtype)
        if cache_key not in weights.frequency_cache:
            exponents = torch.arange(0, dim, 2, device=device).float() / dim
            inv_freq = 1.0 / weights.base_frequency**exponents
            positions = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
            angles = torch.einsum("i,j->ij", positions, inv_freq)
            angles = angles.to(dtype)
            angles = torch.cat((angles, angles), dim=-1)
            cos_components = angles.cos().to(dtype)
            sin_components = angles.sin().to(dtype)
            weights.frequency_cache[cache_key] = (cos_components, sin_components)
        return weights.frequency_cache[cache_key]

    def _rope_rotate_features(self, weights, x: torch.Tensor) -> torch.Tensor:
        """Performs feature rotation by splitting and recombining feature dimensions."""
        feature_dim = x.shape[-1]
        (x1, x2) = (x[..., : feature_dim // 2], x[..., feature_dim // 2 :])
        return torch.cat((-x2, x1), dim=-1)

    def _rope_apply_1d_rope(self, weights, tokens: torch.Tensor, positions: torch.Tensor, cos_comp: torch.Tensor, sin_comp: torch.Tensor) -> torch.Tensor:
        """Applies 1D rotary position embeddings along one dimension."""
        cos = F.embedding(positions, cos_comp)[:, None, :, :]
        sin = F.embedding(positions, sin_comp)[:, None, :, :]
        return tokens * cos + self._rope_rotate_features(weights, tokens) * sin

    def infer_rope(self, weights, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Applies 2D rotary position embeddings to input tokens."""
        assert tokens.size(-1) % 2 == 0, "Feature dimension must be even"
        assert positions.ndim == 3 and positions.shape[-1] == 2, "Positions must have shape (batch_size, n_tokens, 2)"
        feature_dim = tokens.size(-1) // 2
        max_position = int(positions.max()) + 1
        (cos_comp, sin_comp) = self._rope_compute_frequency_components(weights, feature_dim, max_position, tokens.device, tokens.dtype)
        (vertical_features, horizontal_features) = tokens.chunk(2, dim=-1)
        vertical_features = self._rope_apply_1d_rope(weights, vertical_features, positions[..., 0], cos_comp, sin_comp)
        horizontal_features = self._rope_apply_1d_rope(weights, horizontal_features, positions[..., 1], cos_comp, sin_comp)
        return torch.cat((vertical_features, horizontal_features), dim=-1)

    def infer_camera(self, weights, aggregated_tokens_list: list, num_iterations: int = 4) -> list:
        """Forward pass to predict camera parameters."""
        tokens = aggregated_tokens_list[-1]
        pose_tokens = tokens[:, :, 0]
        pose_tokens = weights.token_norm.apply(pose_tokens)
        pred_pose_enc_list = self._camera_trunk_fn(weights, pose_tokens, num_iterations)
        return pred_pose_enc_list

    def _camera_trunk_fn(self, weights, pose_tokens: torch.Tensor, num_iterations: int) -> list:
        """Iteratively refine camera pose predictions."""
        (B, S, C) = pose_tokens.shape
        pred_pose_enc = None
        pred_pose_enc_list = []
        for _ in range(num_iterations):
            if pred_pose_enc is None:
                module_input = self.infer_linear(weights.embed_pose, weights.empty_pose_tokens.tensor.expand(B, S, -1))
            else:
                pred_pose_enc = pred_pose_enc.detach()
                module_input = self.infer_linear(weights.embed_pose, pred_pose_enc)
            (shift_msa, scale_msa, gate_msa) = self.infer_linear(weights.poseLN_modulation, F.silu(module_input)).chunk(3, dim=-1)
            pose_tokens_modulated = gate_msa * modulate(weights.adaln_norm.apply(pose_tokens), shift_msa, scale_msa)
            pose_tokens_modulated = pose_tokens_modulated + pose_tokens
            pose_tokens_modulated = self._infer_blocks(weights.trunk, pose_tokens_modulated)
            pred_pose_enc_delta = self.infer_mlp(weights.pose_branch, weights.trunk_norm.apply(pose_tokens_modulated))
            if pred_pose_enc is None:
                pred_pose_enc = pred_pose_enc_delta
            else:
                pred_pose_enc = pred_pose_enc + pred_pose_enc_delta
            activated_pose = activate_pose(pred_pose_enc, trans_act=weights.trans_act, quat_act=weights.quat_act, fl_act=weights.fl_act)
            pred_pose_enc_list.append(activated_pose)
        return pred_pose_enc_list

    def infer_dpt(
        self, weights, aggregated_tokens_list: List[torch.Tensor], images: torch.Tensor, patch_start_idx: int, frames_chunk_size: int = 8
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass through the DPT head, supports processing by chunking frames.
        Args:
            aggregated_tokens_list (List[Tensor]): List of token tensors from different transformer layers.
            images (Tensor): Input images with shape [B, S, 3, H, W], in range [0, 1].
            patch_start_idx (int): Starting index for patch tokens in the token sequence.
                Used to separate patch tokens from other tokens (e.g., camera or register tokens).
            frames_chunk_size (int, optional): Number of frames to process in each chunk.
                If None or larger than S, all frames are processed at once. Default: 8."""
        (B, S, _, H, W) = images.shape
        if frames_chunk_size is None or frames_chunk_size >= S:
            return self._dpt_forward_impl(weights, aggregated_tokens_list, images, patch_start_idx)
        assert frames_chunk_size > 0
        all_preds = []
        all_conf = []
        for frames_start_idx in range(0, S, frames_chunk_size):
            frames_end_idx = min(frames_start_idx + frames_chunk_size, S)
            if weights.feature_only:
                chunk_output = self._dpt_forward_impl(weights, aggregated_tokens_list, images, patch_start_idx, frames_start_idx, frames_end_idx)
                all_preds.append(chunk_output)
            else:
                (chunk_preds, chunk_conf) = self._dpt_forward_impl(weights, aggregated_tokens_list, images, patch_start_idx, frames_start_idx, frames_end_idx)
                all_preds.append(chunk_preds)
                all_conf.append(chunk_conf)
        if weights.feature_only:
            return torch.cat(all_preds, dim=1)
        else:
            return (torch.cat(all_preds, dim=1), torch.cat(all_conf, dim=1))

    def _dpt_forward_impl(
        self, weights, aggregated_tokens_list: List[torch.Tensor], images: torch.Tensor, patch_start_idx: int, frames_start_idx: int = None, frames_end_idx: int = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Implementation of the forward pass through the DPT head."""
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()
        (B, S, _, H, W) = images.shape
        (patch_h, patch_w) = (H // weights.patch_size, W // weights.patch_size)
        out = []
        dpt_idx = 0
        for layer_idx in weights.intermediate_layer_idx:
            x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]
            x = x.reshape(B * S, -1, x.shape[-1])
            x = weights.norm.apply(x)
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = weights.projects[dpt_idx].apply(x)
            if weights.pos_embed:
                x = self._dpt_apply_pos_embed(weights, x, W, H)
            resize = weights.resize_layers[dpt_idx]
            if dpt_idx < 2:
                x = F.conv_transpose2d(x, resize.weight.tensor, resize.bias.tensor, stride=resize.stride)
            elif resize is not None:
                x = resize.apply(x)
            out.append(x)
            dpt_idx += 1
        out = self._dpt_scratch_forward(weights, out)
        out = custom_interpolate(out, (int(patch_h * weights.patch_size / weights.down_ratio), int(patch_w * weights.patch_size / weights.down_ratio)), mode="bilinear", align_corners=True)
        if weights.pos_embed:
            out = self._dpt_apply_pos_embed(weights, out, W, H)
        if weights.feature_only:
            return out.view(B, S, *out.shape[1:])
        out = weights.scratch.output_conv2[0].apply(out)
        out = F.relu(out, inplace=True)
        out = weights.scratch.output_conv2[1].apply(out)
        (preds, conf) = activate_head(out, activation=weights.activation, conf_activation=weights.conf_activation)
        preds = preds.view(B, S, *preds.shape[1:])
        conf = conf.view(B, S, *conf.shape[1:])
        return (preds, conf)

    def _dpt_apply_pos_embed(self, weights, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        """Apply positional embedding to tensor x."""
        patch_w = x.shape[-1]
        patch_h = x.shape[-2]
        if x.device.type == "npu":
            cache = getattr(self, "_npu_dpt_position_cache", None)
            if cache is None:
                cache = self._npu_dpt_position_cache = {}
            cache_key = (patch_w, patch_h, x.shape[1], W / H, x.dtype, x.device, ratio)
            pos_embed = cache.get(cache_key)
            if pos_embed is None:
                # These small fixed grids are reused across DPT stages. Generate
                # their sinusoidal embedding on CPU to avoid repeated AiCPU trig.
                grid = create_uv_grid(patch_w, patch_h, aspect_ratio=W / H, dtype=x.dtype, device=torch.device("cpu"))
                pos_embed = position_grid_to_embed(grid, x.shape[1])
                pos_embed = (pos_embed * ratio).permute(2, 0, 1).to(x.device)
                cache[cache_key] = pos_embed
            pos_embed = pos_embed[None].expand(x.shape[0], -1, -1, -1)
            return x + pos_embed
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        pos_embed = pos_embed * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed

    def _dpt_scratch_forward(self, weights, features: List[torch.Tensor]) -> torch.Tensor:
        """Forward pass through the fusion blocks."""
        (layer_1, layer_2, layer_3, layer_4) = features
        layer_1_rn = weights.scratch.layer1_rn.apply(layer_1)
        layer_2_rn = weights.scratch.layer2_rn.apply(layer_2)
        layer_3_rn = weights.scratch.layer3_rn.apply(layer_3)
        layer_4_rn = weights.scratch.layer4_rn.apply(layer_4)
        out = self._feature_fusion(weights.scratch.refinenet4, layer_4_rn, size=layer_3_rn.shape[2:])
        del layer_4_rn, layer_4
        out = self._feature_fusion(weights.scratch.refinenet3, out, layer_3_rn, size=layer_2_rn.shape[2:])
        del layer_3_rn, layer_3
        out = self._feature_fusion(weights.scratch.refinenet2, out, layer_2_rn, size=layer_1_rn.shape[2:])
        del layer_2_rn, layer_2
        out = self._feature_fusion(weights.scratch.refinenet1, out, layer_1_rn)
        del layer_1_rn, layer_1
        out = weights.scratch.output_conv1.apply(out)
        return out

    def _residual_conv(self, weights, x):
        """Forward pass."""
        out = weights.activation(x)
        out = weights.conv1.apply(out)
        out = weights.activation(out)
        out = weights.conv2.apply(out)
        return torch.add(out, x)

    def _feature_fusion(self, weights, *xs, size=None):
        """Forward pass."""
        output = xs[0]
        if weights.has_residual:
            res = self._residual_conv(weights.resConfUnit1, xs[1])
            output = torch.add(output, res)
        output = self._residual_conv(weights.resConfUnit2, output)
        if size is None and weights.size is None:
            modifier = {"scale_factor": 2}
        elif size is None:
            modifier = {"size": weights.size}
        else:
            modifier = {"size": size}
        output = custom_interpolate(output, **modifier, mode="bilinear", align_corners=weights.align_corners)
        output = weights.out_conv.apply(output)
        return output
