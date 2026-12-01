# Copyright (c) Meta Platforms, Inc. and affiliates.
# See lightx2v/models/networks/vggt/LICENSE.txt.
# Tracking computations adapted from VGGT, CoTracker and VGGSfM.

import math
from typing import Tuple, Union

import torch
import torch.nn.functional as F
from einops import rearrange


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: Union[int, Tuple[int, int]], return_grid=False) -> torch.Tensor:
    """This function initializes a grid and generates a 2D positional embedding using sine and cosine functions."""
    if isinstance(grid_size, tuple):
        grid_size_h, grid_size_w = grid_size
    else:
        grid_size_h = grid_size_w = grid_size
    grid_h = torch.arange(grid_size_h, dtype=torch.float)
    grid_w = torch.arange(grid_size_w, dtype=torch.float)
    grid = torch.meshgrid(grid_w, grid_h, indexing="xy")
    grid = torch.stack(grid, dim=0)
    grid = grid.reshape([2, 1, grid_size_h, grid_size_w])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if return_grid:
        return (pos_embed.reshape(1, grid_size_h, grid_size_w, -1).permute(0, 3, 1, 2), grid)
    return pos_embed.reshape(1, grid_size_h, grid_size_w, -1).permute(0, 3, 1, 2)


def get_2d_sincos_pos_embed_from_grid(embed_dim: int, grid: torch.Tensor) -> torch.Tensor:
    """This function generates a 2D positional embedding from a given grid using sine and cosine functions."""
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    emb = torch.cat([emb_h, emb_w], dim=2)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    """This function generates a 1D positional embedding from a given grid using sine and cosine functions."""
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.double)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = torch.einsum("m,d->md", pos, omega)
    emb_sin = torch.sin(out)
    emb_cos = torch.cos(out)
    emb = torch.cat([emb_sin, emb_cos], dim=1)
    return emb[None].float()


def get_2d_embedding(xy: torch.Tensor, C: int, cat_coords: bool = True) -> torch.Tensor:
    """This function generates a 2D positional embedding from given coordinates using sine and cosine functions."""
    B, N, D = xy.shape
    assert D == 2
    x = xy[:, :, 0:1]
    y = xy[:, :, 1:2]
    div_term = (torch.arange(0, C, 2, device=xy.device, dtype=torch.float32) * (1000.0 / C)).reshape(1, 1, int(C / 2))
    pe_x = torch.zeros(B, N, C, device=xy.device, dtype=torch.float32)
    pe_y = torch.zeros(B, N, C, device=xy.device, dtype=torch.float32)
    pe_x[:, :, 0::2] = torch.sin(x * div_term)
    pe_x[:, :, 1::2] = torch.cos(x * div_term)
    pe_y[:, :, 0::2] = torch.sin(y * div_term)
    pe_y[:, :, 1::2] = torch.cos(y * div_term)
    pe = torch.cat([pe_x, pe_y], dim=2)
    if cat_coords:
        pe = torch.cat([xy, pe], dim=2)
    return pe


def bilinear_sampler(input, coords, align_corners=True, padding_mode="border"):
    """Sample a tensor using bilinear interpolation"""
    coords = coords.detach().clone()
    coords = coords.to(input.device).to(input.dtype)
    sizes = input.shape[2:]
    assert len(sizes) in [2, 3]
    if len(sizes) == 3:
        coords = coords[..., [1, 2, 0]]
    if align_corners:
        scale = torch.tensor([2 / max(size - 1, 1) for size in reversed(sizes)], device=coords.device, dtype=coords.dtype)
    else:
        scale = torch.tensor([2 / size for size in reversed(sizes)], device=coords.device, dtype=coords.dtype)
    coords.mul_(scale)
    coords.sub_(1)
    return F.grid_sample(input, coords, align_corners=align_corners, padding_mode=padding_mode)


def sample_features4d(input, coords):
    """Sample spatial features"""
    B, _, _, _ = input.shape
    coords = coords.unsqueeze(2)
    feats = bilinear_sampler(input, coords)
    return feats.permute(0, 2, 1, 3).view(B, -1, feats.shape[1] * feats.shape[3])


class CorrBlock:
    def __init__(self, fmaps, num_levels=4, radius=4, padding_mode="zeros"):
        """Build a pyramid of feature maps from the input."""
        B, S, C, H, W = fmaps.shape
        self.S, self.C, self.H, self.W = (S, C, H, W)
        self.num_levels = num_levels
        self.radius = radius
        self.padding_mode = padding_mode
        self.fmaps_pyramid = [fmaps]
        current_fmaps = fmaps
        for i in range(num_levels - 1):
            B, S, C, H, W = current_fmaps.shape
            current_fmaps = current_fmaps.reshape(B * S, C, H, W)
            current_fmaps = F.avg_pool2d(current_fmaps, kernel_size=2, stride=2)
            _, _, H_new, W_new = current_fmaps.shape
            current_fmaps = current_fmaps.reshape(B, S, C, H_new, W_new)
            self.fmaps_pyramid.append(current_fmaps)
        r = self.radius
        dx = torch.linspace(-r, r, 2 * r + 1, device=fmaps.device, dtype=fmaps.dtype)
        dy = torch.linspace(-r, r, 2 * r + 1, device=fmaps.device, dtype=fmaps.dtype)
        self.delta = torch.stack(torch.meshgrid(dy, dx, indexing="ij"), dim=-1)

    def corr_sample(self, targets, coords):
        """Instead of storing the entire correlation pyramid, we compute each level's correlation"""
        B, S, N, C = targets.shape
        out_pyramid = []
        for i, fmaps in enumerate(self.fmaps_pyramid):
            B, S, C, H, W = fmaps.shape
            fmap2s = fmaps.view(B, S, C, H * W)
            fmap1 = targets
            corrs = compute_corr_level(fmap1, fmap2s, C)
            corrs = corrs.view(B, S, N, H, W)
            centroid_lvl = coords.reshape(B * S * N, 1, 1, 2) / 2**i
            delta_lvl = self.delta.to(coords.device).to(coords.dtype)
            coords_lvl = centroid_lvl + delta_lvl.view(1, 2 * self.radius + 1, 2 * self.radius + 1, 2)
            corrs_sampled = bilinear_sampler(corrs.reshape(B * S * N, 1, H, W), coords_lvl, padding_mode=self.padding_mode)
            corrs_sampled = corrs_sampled.view(B, S, N, -1)
            out_pyramid.append(corrs_sampled)
        out = torch.cat(out_pyramid, dim=-1).contiguous()
        return out


def compute_corr_level(fmap1, fmap2s, C):
    corrs = torch.matmul(fmap1, fmap2s)
    corrs = corrs.view(fmap1.shape[0], fmap1.shape[1], fmap1.shape[2], -1)
    return corrs / math.sqrt(C)


class VGGTTrackingInfer:
    def _tracking_attention(self, weights, query, context=None, mask=None):
        projection = weights.in_proj_weight.tensor
        bias = weights.in_proj_bias.tensor
        out_weight, out_bias = (weights.out_proj.weight.t(), weights.out_proj.bias)
        if context is None and torch.backends.mha.get_fastpath_enabled() and (not torch.is_autocast_enabled()) and (query.dtype == projection.dtype):
            return torch._native_multi_head_attention(query, query, query, 384, 8, projection, bias, out_weight, out_bias, mask, True, True, None)[0]
        if context is None:
            q = k = v = query.transpose(1, 0)
        else:
            q, k = (query.transpose(1, 0), context.transpose(1, 0))
            v = k
        output, _ = F.multi_head_attention_forward(q, k, v, 384, 8, projection, bias, None, None, False, 0.0, out_weight, out_bias, training=False, attn_mask=mask)
        return output.transpose(1, 0)

    def infer_tracking_block(self, weights, x):
        x = weights.norm1.apply(x)
        x = x + self._tracking_attention(weights.attention, x)
        return x + self.infer_mlp(weights.mlp, weights.norm2.apply(x))

    def infer_tracking_cross_block(self, weights, x, context, mask=None):
        x, context = (weights.norm1.apply(x), weights.norm_context.apply(context))
        x = x + self._tracking_attention(weights.attention, x, context, mask)
        return x + self.infer_mlp(weights.mlp, weights.norm2.apply(x))

    def infer_tracker(self, weights, query_points, fmaps, iters=4):
        """query_points: B x N x 2, the number of batches, tracks, and xy"""
        B, N, D = query_points.shape
        B, S, C, HH, WW = fmaps.shape
        assert D == 2, "Input points must be 2D coordinates"
        fmaps = weights.fmap_norm.apply(fmaps.permute(0, 1, 3, 4, 2))
        fmaps = fmaps.permute(0, 1, 4, 2, 3)
        query_points = query_points / float(weights.stride)
        coords = query_points.clone().reshape(B, 1, N, 2).repeat(1, S, 1, 1)
        query_track_feat = sample_features4d(fmaps[:, 0], coords[:, 0])
        track_feats = query_track_feat.unsqueeze(1).repeat(1, S, 1, 1)
        coords_backup = coords.clone()
        fcorr_fn = CorrBlock(fmaps, num_levels=weights.corr_levels, radius=weights.corr_radius)
        coord_preds = []
        for _ in range(iters):
            coords = coords.detach()
            fcorrs = fcorr_fn.corr_sample(track_feats, coords)
            corr_dim = fcorrs.shape[3]
            fcorrs_ = fcorrs.permute(0, 2, 1, 3).reshape(B * N, S, corr_dim)
            fcorrs_ = self.infer_mlp(weights.corr_mlp, fcorrs_)
            flows = (coords - coords[:, 0:1]).permute(0, 2, 1, 3).reshape(B * N, S, 2)
            flows_emb = get_2d_embedding(flows, weights.flows_emb_dim, cat_coords=False)
            flows_emb = torch.cat([flows_emb, flows / weights.max_scale, flows / weights.max_scale], dim=-1)
            track_feats_ = track_feats.permute(0, 2, 1, 3).reshape(B * N, S, weights.latent_dim)
            transformer_input = torch.cat([flows_emb, fcorrs_, track_feats_], dim=2)
            pos_embed = get_2d_sincos_pos_embed(weights.transformer_dim, grid_size=(HH, WW)).to(query_points.device)
            sampled_pos_emb = sample_features4d(pos_embed.expand(B, -1, -1, -1), coords[:, 0])
            sampled_pos_emb = rearrange(sampled_pos_emb, "b n c -> (b n) c").unsqueeze(1)
            x = transformer_input + sampled_pos_emb
            query_ref_token = torch.cat([weights.query_ref_token.tensor[:, 0:1], weights.query_ref_token.tensor[:, 1:2].expand(-1, S - 1, -1)], dim=1)
            x = x + query_ref_token.to(x.device).to(x.dtype)
            x = rearrange(x, "(b n) s d -> b n s d", b=B)
            delta, _ = self.infer_updateformer(weights.updateformer, x)
            delta = rearrange(delta, " b n s d -> (b n) s d", b=B)
            delta_coords_ = delta[:, :, :2]
            delta_feats_ = delta[:, :, 2:]
            track_feats_ = track_feats_.reshape(B * N * S, weights.latent_dim)
            delta_feats_ = delta_feats_.reshape(B * N * S, weights.latent_dim)
            track_feats_ = F.gelu(self.infer_linear(weights.ffeat_updater, F.group_norm(delta_feats_, 1, weights.ffeat_norm_weight.tensor, weights.ffeat_norm_bias.tensor, eps=1e-05))) + track_feats_
            track_feats = track_feats_.reshape(B, N, S, weights.latent_dim).permute(0, 2, 1, 3)
            coords = coords + delta_coords_.reshape(B, N, S, 2).permute(0, 2, 1, 3)
            coords[:, 0] = coords_backup[:, 0]
            coord_preds.append(coords * weights.stride)
        vis_e = self.infer_linear(weights.vis_predictor, track_feats.reshape(B * S * N, weights.latent_dim)).reshape(B, S, N)
        vis_e = torch.sigmoid(vis_e)
        conf_e = self.infer_linear(weights.conf_predictor, track_feats.reshape(B * S * N, weights.latent_dim)).reshape(B, S, N)
        conf_e = torch.sigmoid(conf_e)
        return (coord_preds, vis_e, conf_e)

    def infer_updateformer(self, weights, input_tensor, mask=None):
        input_tensor = weights.input_norm.apply(input_tensor)
        tokens = self.infer_linear(weights.input_transform, input_tensor)
        init_tokens = tokens
        B, _, T, _ = tokens.shape
        virtual_tokens = weights.virual_tracks.tensor.repeat(B, 1, T, 1)
        tokens = torch.cat([tokens, virtual_tokens], dim=1)
        _, N, _, _ = tokens.shape
        j = 0
        for i in range(len(weights.time_blocks)):
            time_tokens = tokens.contiguous().view(B * N, T, -1)
            time_tokens = self.infer_tracking_block(weights.time_blocks[i], time_tokens)
            tokens = time_tokens.view(B, N, T, -1)
            space_tokens = tokens.permute(0, 2, 1, 3).contiguous().view(B * T, N, -1)
            point_tokens = space_tokens[:, : N - weights.num_virtual_tracks]
            virtual_tokens = space_tokens[:, N - weights.num_virtual_tracks :]
            virtual_tokens = self.infer_tracking_cross_block(weights.space_virtual2point_blocks[j], virtual_tokens, point_tokens, mask=mask)
            virtual_tokens = self.infer_tracking_block(weights.space_virtual_blocks[j], virtual_tokens)
            point_tokens = self.infer_tracking_cross_block(weights.space_point2virtual_blocks[j], point_tokens, virtual_tokens, mask=mask)
            space_tokens = torch.cat([point_tokens, virtual_tokens], dim=1)
            tokens = space_tokens.view(B, T, N, -1).permute(0, 2, 1, 3)
            j += 1
        tokens = tokens[:, : N - weights.num_virtual_tracks]
        tokens = tokens + init_tokens
        tokens = weights.output_norm.apply(tokens)
        flow = self.infer_linear(weights.flow_head, tokens)
        return (flow, None)
