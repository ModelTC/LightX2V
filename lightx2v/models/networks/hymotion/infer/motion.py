"""BF16 transformer evaluation and FP32 native flow sampling."""

import torch
import torch.distributed as dist
from torch import Tensor

from lightx2v.models.schedulers.hymotion.flow import euler_sample, noise_from_seeds


def length_to_mask(lengths: Tensor, max_len: int) -> Tensor:
    """
        lengths: (B, 1)
        max_len: int
    Returns: (B, max_len)
    """
    lengths = lengths.unsqueeze(1)
    mask = torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths
    return mask


def build_attention_mask(weights, motion_mask, text_mask):
    """Combine fixed motion attention and request padding once before Euler sampling."""
    valid = torch.cat((motion_mask, text_mask), dim=1)
    batch, length = valid.shape
    motion_len = motion_mask.shape[1]
    mask = torch.zeros((batch, 1, length, length), device=valid.device, dtype=torch.float32)
    mask[:, :, :motion_len, :motion_len] = weights.motion_mask
    mask.masked_fill_(~valid[:, None, None, :], float("-inf"))
    # Text tokens cannot attend to motion tokens.
    mask[:, :, motion_len:, :motion_len] = float("-inf")
    return mask


@torch.no_grad()
def generate_motion(weights, text, seeds, num_frames, steps, cfg_scale, hidden_state_dict, infer_fn, post_infer, use_special_game_feat=False, cfg_group=None):
    device = weights.null_vtxt_feat.device
    length = min(max(num_frames, 20), weights.train_frames)
    repeat = len(seeds)
    vtxt_input = hidden_state_dict["text_vec_raw"]
    ctxt_input = hidden_state_dict["text_ctxt_raw"]
    ctxt_length = hidden_state_dict["text_ctxt_raw_length"]
    ctxt_mask_temporal = length_to_mask(ctxt_length, ctxt_input.shape[1])
    if use_special_game_feat and weights.enable_special_game_feat:
        vtxt_input = vtxt_input + weights.special_game_vtxt_feat.to(vtxt_input).expand(repeat, 1, -1)
        ctxt_input = ctxt_input.clone()
        lengths = ctxt_mask_temporal.sum(dim=1).long()
        in_place = lengths < ctxt_input.shape[1]
        indices = torch.nonzero(in_place, as_tuple=False).squeeze(1)
        ctxt_input[indices, lengths[indices]] = weights.special_game_ctxt_feat.to(ctxt_input).reshape(-1)
        full = ~in_place
        if full.any():
            suffix = torch.zeros_like(ctxt_input[:, :1])
            suffix[full] = weights.special_game_ctxt_feat.to(ctxt_input).expand(int(full.sum()), 1, -1)
            ctxt_input = torch.cat((ctxt_input, suffix), dim=1)
        # The native pipeline rebuilds the mask from the original lengths after injection.
        ctxt_mask_temporal = length_to_mask(ctxt_length, ctxt_input.shape[1])
    x_length = torch.full((repeat,), length, device=device, dtype=torch.long)
    x_mask_temporal = length_to_mask(x_length, weights.train_frames)
    text_guidance_scale = cfg_scale if cfg_scale is not None else weights.text_guidance_scale
    do_classifier_free_guidance = text_guidance_scale > 1.0
    if cfg_group is not None and not do_classifier_free_guidance:
        raise ValueError("CFG parallelism requires conditional generation with cfg_scale > 1")
    if do_classifier_free_guidance:
        silent_text_feat = weights.null_vtxt_feat.to(vtxt_input.dtype).expand(*vtxt_input.shape)
        silent_ctxt_input = weights.null_ctxt_input.to(ctxt_input.dtype).expand_as(ctxt_input)
        if cfg_group is None:
            vtxt_input = torch.cat([silent_text_feat, vtxt_input], dim=0)
            ctxt_input = torch.cat([silent_ctxt_input, ctxt_input], dim=0)
            ctxt_mask_temporal = torch.cat([ctxt_mask_temporal] * 2, dim=0)
            x_mask_temporal = torch.cat([x_mask_temporal] * 2, dim=0)
        elif dist.get_rank(cfg_group) == 0:
            vtxt_input, ctxt_input = silent_text_feat, silent_ctxt_input

    ctxt_mask_temporal = ctxt_mask_temporal.to(device)
    attn_mask = build_attention_mask(weights, x_mask_temporal, ctxt_mask_temporal)

    batch_cfg = do_classifier_free_guidance and cfg_group is None

    def fn(t: Tensor, x: Tensor) -> Tensor:
        x_input = torch.cat([x] * 2, dim=0) if batch_cfg else x
        inputs = dict(x=x_input, ctxt_input=ctxt_input, vtxt_input=vtxt_input, timesteps=t.expand(x_input.shape[0]), attn_mask=attn_mask, ctxt_mask_temporal=ctxt_mask_temporal)
        x_pred = infer_fn(inputs)
        if do_classifier_free_guidance:
            if cfg_group is None:
                x_pred_basic, x_pred_text = x_pred.chunk(2, dim=0)
            else:
                branches = [torch.empty_like(x_pred) for _ in range(2)]
                dist.all_gather(branches, x_pred.contiguous(), group=cfg_group)
                x_pred_basic, x_pred_text = branches
            x_pred = x_pred_basic + text_guidance_scale * (x_pred_text - x_pred_basic)
        return x_pred

    t = torch.linspace(0, 1, steps + 1, device=device)
    y0 = noise_from_seeds(torch.zeros(1, weights.train_frames, weights.motion_transformer.motion_input_dim, device=device), seeds, random_generator_on_gpu=weights.random_generator_on_gpu)
    sampled = euler_sample(fn, y0, t, **weights._noise_scheduler_cfg)[:, :length, ...].clone()
    output_dict = post_infer(weights, sampled)
    return {**output_dict, "text": text}
