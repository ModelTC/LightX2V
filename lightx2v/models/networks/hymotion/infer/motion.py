"""BF16 transformer evaluation and FP32 native flow sampling."""

import torch
from torch import Tensor

from lightx2v.models.schedulers.hymotion.flow import noise_from_seeds, odeint


class HYMotionTransformerInfer:
    @staticmethod
    def infer(weights, inputs):
        # Matrix/attention work is BF16; integration and guidance stay FP32.
        with torch.autocast(inputs["x"].device.type, dtype=torch.bfloat16):
            prediction = weights(
                x=inputs["x"].to(torch.bfloat16),
                ctxt_input=inputs["ctxt_input"],
                vtxt_input=inputs["vtxt_input"],
                timesteps=inputs["timesteps"],
                x_mask_temporal=inputs["x_mask_temporal"],
                ctxt_mask_temporal=inputs["ctxt_mask_temporal"],
            )
        return prediction.float()


def length_to_mask(lengths: Tensor, max_len: int) -> Tensor:
    """
        lengths: (B, 1)
        max_len: int
    Returns: (B, max_len)
    """
    assert lengths.max() <= max_len, f"lengths.max()={lengths.max()} > max_len={max_len}"
    if lengths.ndim == 1:
        lengths = lengths.unsqueeze(1)
    mask = torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths
    return mask


@torch.no_grad()
def generate_motion(weights, text, seeds, num_frames, steps, cfg_scale, hidden_state_dict, infer_fn, post_infer):
    device = weights.null_vtxt_feat.device
    length = num_frames
    if length > weights.train_frames or length < min(weights.train_frames, 20):
        length = min(length, weights.train_frames)
        length = max(length, min(weights.train_frames, 20))
    repeat = len(seeds)
    if not weights.uncondition_mode:
        if hidden_state_dict is None:
            raise ValueError("Use HYMotionModel.generate to construct native text conditioning")
        vtxt_input = hidden_state_dict["text_vec_raw"]
        ctxt_input = hidden_state_dict["text_ctxt_raw"]
        ctxt_length = hidden_state_dict["text_ctxt_raw_length"]
        if len(vtxt_input.shape) == 2 and len(ctxt_input.shape) == 2:
            vtxt_input = vtxt_input[None].repeat(repeat, 1, 1)
            ctxt_input = ctxt_input[None].repeat(repeat, 1, 1)
            ctxt_length = ctxt_length.repeat(repeat)
    else:
        vtxt_input = weights.null_vtxt_feat.expand(repeat, 1, -1)
        ctxt_input = weights.null_ctxt_input.expand(repeat, 1, -1)
        ctxt_length = torch.tensor([1]).expand(repeat)
    assert len(vtxt_input.shape) == 3, f"vtxt_input.shape: {vtxt_input.shape}, should be (B, 1, D)"
    assert len(ctxt_input.shape) == 3, f"ctxt_input.shape: {ctxt_input.shape}, should be (B, 1, D)"
    assert len(ctxt_length.shape) == 1, f"ctxt_length.shape: {ctxt_length.shape}, should be (B,)"
    ctxt_mask_temporal = length_to_mask(ctxt_length, ctxt_input.shape[1])
    x_length = torch.LongTensor([length] * repeat).to(device)
    x_mask_temporal = length_to_mask(x_length, weights.train_frames)
    text_guidance_scale = cfg_scale if cfg_scale is not None else weights.text_guidance_scale
    do_classifier_free_guidance = text_guidance_scale > 1.0 and (not weights.uncondition_mode)
    if do_classifier_free_guidance is True:
        silent_text_feat = weights.null_vtxt_feat.to(vtxt_input.dtype).expand(*vtxt_input.shape)
        vtxt_input = torch.cat([silent_text_feat, vtxt_input], dim=0)
        if weights.enable_ctxt_null_feat:
            silent_ctxt_input = weights.null_ctxt_input.to(ctxt_input.dtype).expand(*ctxt_input.shape)
        else:
            silent_ctxt_input = ctxt_input
        ctxt_input = torch.cat([silent_ctxt_input, ctxt_input], dim=0)
        ctxt_mask_temporal = torch.cat([ctxt_mask_temporal] * 2, dim=0)
        x_mask_temporal = torch.cat([x_mask_temporal] * 2, dim=0)

    def fn(t: Tensor, x: Tensor) -> Tensor:
        x_input = torch.cat([x] * 2, dim=0) if do_classifier_free_guidance else x
        inputs = dict(x=x_input, ctxt_input=ctxt_input, vtxt_input=vtxt_input, timesteps=t.expand(x_input.shape[0]), x_mask_temporal=x_mask_temporal, ctxt_mask_temporal=ctxt_mask_temporal)
        x_pred = infer_fn(inputs)
        if do_classifier_free_guidance:
            x_pred_basic, x_pred_text = x_pred.chunk(2, dim=0)
            x_pred = x_pred_basic + text_guidance_scale * (x_pred_text - x_pred_basic)
        return x_pred

    t = torch.linspace(0, 1, steps + 1, device=device)
    y0 = noise_from_seeds(torch.zeros(1, weights.train_frames, weights._network_module_args["input_dim"], device=device), seeds, random_generator_on_gpu=weights.random_generator_on_gpu)
    trajectory = odeint(fn, y0, t, **weights._noise_scheduler_cfg)
    sampled = trajectory[-1][:, :length, ...].clone()
    output_dict = post_infer(weights, sampled)
    return {**output_dict, "text": text}
