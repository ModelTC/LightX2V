from types import MethodType

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_qwenimage import QwenDoubleStreamAttnProcessor2_0, QwenImageTransformerBlock, apply_rotary_emb_qwen
from loguru import logger

from ..normalization import adaptive_norm
from ..rotary import mlu_complex_rope, supports_mlu_complex_rope


def rotate_joint_qk(image_q, image_k, text_q, text_k, frequencies):
    image_freq, text_freq = frequencies
    if supports_mlu_complex_rope(image_q, image_k, image_freq) and supports_mlu_complex_rope(text_q, text_k, text_freq):
        return mlu_complex_rope(torch.cat((text_q, image_q), dim=1), torch.cat((text_k, image_k), dim=1), torch.cat((text_freq, image_freq)))

    def rotate_pair(text, image):
        return torch.cat((apply_rotary_emb_qwen(text, text_freq, use_real=False), apply_rotary_emb_qwen(image, image_freq, use_real=False)), dim=1)

    return rotate_pair(text_q, image_q), rotate_pair(text_k, image_k)


class MluQwenRotaryProcessor(QwenDoubleStreamAttnProcessor2_0):
    def __init__(self, original):
        super().__init__()
        self._attention_backend = original._attention_backend
        self._parallel_config = original._parallel_config

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None, attention_mask=None, image_rotary_emb=None):
        if not attn.training or hidden_states.device.type != "mlu" or image_rotary_emb is None or encoder_hidden_states is None or self._parallel_config is not None:
            return super().__call__(attn, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, attention_mask, image_rotary_emb)

        def project(layer, x, norm=None):
            tensor = layer(x).unflatten(-1, (attn.heads, -1))
            return norm(tensor) if norm is not None else tensor

        image_q = project(attn.to_q, hidden_states, attn.norm_q)
        image_k = project(attn.to_k, hidden_states, attn.norm_k)
        image_v = project(attn.to_v, hidden_states)
        text_q = project(attn.add_q_proj, encoder_hidden_states, attn.norm_added_q)
        text_k = project(attn.add_k_proj, encoder_hidden_states, attn.norm_added_k)
        text_v = project(attn.add_v_proj, encoder_hidden_states)
        query, key = rotate_joint_qk(image_q, image_k, text_q, text_k, image_rotary_emb)
        value = torch.cat((text_v, image_v), dim=1)
        joint = dispatch_attention_fn(query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False, backend=self._attention_backend)
        text, image = joint.flatten(2, 3).to(query.dtype).split((text_q.size(1), image_q.size(1)), dim=1)
        image = attn.to_out[0](image.contiguous())
        if len(attn.to_out) > 1:
            image = attn.to_out[1](image)
        return image, attn.to_add_out(text.contiguous())


def _modulate(norm, x, params):
    shift, scale, gate = params.chunk(3, dim=-1)
    return adaptive_norm(norm, x, scale, shift), gate[:, None]


def _adaptive_block(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, temb, image_rotary_emb=None, joint_attention_kwargs=None, modulate_index=None):
    if not self.training or self.zero_cond_t or modulate_index is not None or hidden_states.dtype != torch.bfloat16 or encoder_hidden_states.dtype != torch.bfloat16:
        return QwenImageTransformerBlock.forward(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, temb, image_rotary_emb, joint_attention_kwargs, modulate_index)
    image_params1, image_params2 = self.img_mod(temb).chunk(2, dim=-1)
    text_params1, text_params2 = self.txt_mod(temb).chunk(2, dim=-1)
    image, image_gate = _modulate(self.img_norm1, hidden_states, image_params1)
    text, text_gate = _modulate(self.txt_norm1, encoder_hidden_states, text_params1)
    image, text = self.attn(
        hidden_states=image,
        encoder_hidden_states=text,
        encoder_hidden_states_mask=encoder_hidden_states_mask,
        image_rotary_emb=image_rotary_emb,
        **(joint_attention_kwargs or {}),
    )
    hidden_states = hidden_states + image_gate * image
    encoder_hidden_states = encoder_hidden_states + text_gate * text
    image, image_gate = _modulate(self.img_norm2, hidden_states, image_params2)
    text, text_gate = _modulate(self.txt_norm2, encoder_hidden_states, text_params2)
    image = hidden_states + image_gate * self.img_mlp(image)
    text = encoder_hidden_states + text_gate * self.txt_mlp(text)
    return text, image


def configure(transformer, features):
    if "complex_rope" in features:
        try:
            from torch_mlu_ops import apply_rotary  # noqa: F401
        except ImportError:
            logger.warning("[train] MLU complex_rope unavailable: torch_mlu_ops.apply_rotary is missing")
            features = features - {"complex_rope"}
    for block in transformer.transformer_blocks:
        if type(block) is QwenImageTransformerBlock:
            if "adaptive_layer_norm" in features and "forward" not in vars(block):
                block.forward = MethodType(_adaptive_block, block)
            if "complex_rope" in features and type(block.attn.processor) is QwenDoubleStreamAttnProcessor2_0:
                block.attn.set_processor(MluQwenRotaryProcessor(block.attn.processor))
