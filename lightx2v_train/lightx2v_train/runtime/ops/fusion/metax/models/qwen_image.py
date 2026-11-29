"""Optional MetaX training operators for the Qwen Image double-stream blocks."""

from types import MethodType

import torch
from diffusers.models.activations import GELU
from diffusers.models.attention import FeedForward
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_qwenimage import QwenDoubleStreamAttnProcessor2_0, QwenImageTransformerBlock, apply_rotary_emb_qwen

from ..shared_qkv_input import project_image_qkv


def _rotate_and_join(image_q, image_k, text_q, text_k, frequencies, fused):
    if frequencies is not None:
        image_freqs, text_freqs = frequencies
        if fused:
            from ..joint_rope import JointRoPE, supports_joint_rope

            if supports_joint_rope(image_q, image_k, text_q, text_k, image_freqs, text_freqs):
                return JointRoPE.apply(text_q, text_k, image_q, image_k, text_freqs, image_freqs)
        image_q = apply_rotary_emb_qwen(image_q, image_freqs, use_real=False)
        image_k = apply_rotary_emb_qwen(image_k, image_freqs, use_real=False)
        text_q = apply_rotary_emb_qwen(text_q, text_freqs, use_real=False)
        text_k = apply_rotary_emb_qwen(text_k, text_freqs, use_real=False)
    return torch.cat((text_q, image_q), dim=1), torch.cat((text_k, image_k), dim=1)


class QwenTrainingAttnProcessor(QwenDoubleStreamAttnProcessor2_0):
    def __init__(self, original, fusions, deterministic):
        super().__init__()
        self._attention_backend = original._attention_backend
        self._parallel_config = original._parallel_config
        self.fusions = fusions
        self.deterministic = deterministic

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None, attention_mask=None, image_rotary_emb=None):
        supported_backend = self._attention_backend in (None, "native") or (self.deterministic and self._attention_backend == "flash")
        if (
            not attn.training
            or not hidden_states.is_cuda
            or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.bfloat16
            or attn.heads != 24
            or attn.inner_dim != 3072
            or hidden_states.shape[0] != 1
            or encoder_hidden_states is None
            or encoder_hidden_states_mask is not None
            or attention_mask is not None
            or self._parallel_config is not None
            or not supported_backend
        ):
            return super().__call__(attn, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, attention_mask, image_rotary_emb)

        head_dim = attn.inner_dim // attn.heads
        projections = (attn.to_q, attn.to_k, attn.to_v)
        image_q, image_k, image_v = (t.unflatten(-1, (-1, head_dim)) for t in project_image_qkv(hidden_states, projections, "shared_qkv_input" in self.fusions))
        text_q = attn.add_q_proj(encoder_hidden_states).unflatten(-1, (-1, head_dim))
        text_k = attn.add_k_proj(encoder_hidden_states).unflatten(-1, (-1, head_dim))
        text_v = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (-1, head_dim))

        if "qk_rms_norm" in self.fusions:
            from ..qk_rms_norm import normalize_image_qk

            image_q, image_k = normalize_image_qk(image_q, image_k, attn.norm_q, attn.norm_k, fused=True)
        else:
            image_q = attn.norm_q(image_q) if attn.norm_q is not None else image_q
            image_k = attn.norm_k(image_k) if attn.norm_k is not None else image_k
        text_q = attn.norm_added_q(text_q) if attn.norm_added_q is not None else text_q
        text_k = attn.norm_added_k(text_k) if attn.norm_added_k is not None else text_k

        query, key = _rotate_and_join(image_q, image_k, text_q, text_k, image_rotary_emb, "joint_rope" in self.fusions)
        value = torch.cat((text_v, image_v), dim=1)
        if self.deterministic:
            from flash_attn import flash_attn_func

            output = flash_attn_func(query, key, value, deterministic=True)
        else:
            output = dispatch_attention_fn(query, key, value, dropout_p=0.0, is_causal=False, backend=self._attention_backend)
        output = output.flatten(2, 3).to(query.dtype)
        text, image = output.split((text_q.shape[1], image_q.shape[1]), dim=1)
        image = attn.to_out[0](image.contiguous())
        if len(attn.to_out) > 1:
            image = attn.to_out[1](image)
        return image, attn.to_add_out(text.contiguous())


def configure(transformer, features, *, deterministic=False):
    for block in transformer.transformer_blocks:
        if type(block) is not QwenImageTransformerBlock:
            continue
        if "trainable_scale_shift" in features and "_modulate" not in vars(block):
            block._modulate = MethodType(modulate_with_trainable_affine, block)
        if "modulated_layer_norm" in features and "forward" not in vars(block):
            block.forward = MethodType(forward_with_modulated_norm, block)
        if (deterministic or features - {"modulated_layer_norm", "trainable_scale_shift"}) and type(block.attn.processor) is QwenDoubleStreamAttnProcessor2_0:
            processor = QwenTrainingAttnProcessor(block.attn.processor, features, deterministic)
            block.attn.set_processor(processor)


def modulate_with_trainable_affine(self, x, mod_params, index=None):
    if (
        not self.training
        or index is not None
        or not x.is_cuda
        or x.ndim != 3
        or x.size(0) != 1
        or x.numel() == 0
        or x.dtype != torch.float32
        or not x.is_contiguous()
        or mod_params.device != x.device
        or mod_params.dtype != torch.bfloat16
        or mod_params.shape != (1, 3 * x.size(-1))
        or mod_params.stride(-1) != 1
    ):
        return QwenImageTransformerBlock._modulate(self, x, mod_params, index)

    from ..normalization import TrainableAffine

    shift, scale, gate = (part.unsqueeze(1) for part in mod_params.chunk(3, dim=-1))
    return TrainableAffine.apply(x, scale, shift), gate


def _image_modulation(block, norm, states, params, output_dtype):
    shift, scale, gate = params.chunk(3, dim=-1)
    if (
        type(norm) is torch.nn.LayerNorm
        and norm.normalized_shape == (states.size(-1),)
        and norm.weight is None
        and norm.bias is None
        and not (norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks)
        and not params.requires_grad
        and states.is_contiguous()
        and shift.is_contiguous()
        and scale.is_contiguous()
        and states.dtype == params.dtype == torch.bfloat16
        and params.shape == (1, 3 * states.size(-1))
    ):
        from ..normalization import ModulatedLayerNorm

        return ModulatedLayerNorm.apply(states, scale, shift, norm.eps, output_dtype), gate.unsqueeze(1)
    return block._modulate(norm(states), params)


def forward_with_modulated_norm(
    self,
    hidden_states,
    encoder_hidden_states,
    encoder_hidden_states_mask,
    temb,
    image_rotary_emb=None,
    joint_attention_kwargs=None,
    modulate_index=None,
):
    if (
        not self.training
        or self.zero_cond_t
        or modulate_index is not None
        or not hidden_states.is_cuda
        or hidden_states.ndim != 3
        or hidden_states.size(0) != 1
        or hidden_states.size(-1) != 3072
        or hidden_states.dtype != torch.bfloat16
        or encoder_hidden_states.dtype != torch.bfloat16
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
    ):
        return QwenImageTransformerBlock.forward(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, temb, image_rotary_emb, joint_attention_kwargs, modulate_index)

    img_mod1, img_mod2 = self.img_mod(temb).chunk(2, dim=-1)
    txt_mod1, txt_mod2 = self.txt_mod(temb).chunk(2, dim=-1)
    image, img_gate = _image_modulation(self, self.img_norm1, hidden_states, img_mod1, torch.float32)
    text, txt_gate = self._modulate(self.txt_norm1(encoder_hidden_states), txt_mod1)
    image, text = self.attn(
        hidden_states=image,
        encoder_hidden_states=text,
        encoder_hidden_states_mask=encoder_hidden_states_mask,
        image_rotary_emb=image_rotary_emb,
        **(joint_attention_kwargs or {}),
    )
    hidden_states = hidden_states + img_gate * image
    encoder_hidden_states = encoder_hidden_states + txt_gate * text

    # The standard GELU MLP consumes BF16 at its first linear projection.
    activation = self.img_mlp.net[0] if type(self.img_mlp) is FeedForward else None
    bf16_linear = (
        type(activation) is GELU
        and type(activation.proj) is torch.nn.Linear
        and activation.proj.weight.dtype == torch.bfloat16
        and not any(layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks or layer._backward_pre_hooks for layer in (self.img_mlp, activation, activation.proj))
    )
    image, img_gate = _image_modulation(self, self.img_norm2, hidden_states, img_mod2, torch.bfloat16 if bf16_linear else torch.float32)
    hidden_states = hidden_states + img_gate * self.img_mlp(image)
    text, txt_gate = self._modulate(self.txt_norm2(encoder_hidden_states), txt_mod2)
    return encoder_hidden_states + txt_gate * self.txt_mlp(text), hidden_states
