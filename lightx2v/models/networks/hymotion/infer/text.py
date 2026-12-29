"""Qwen3/CLIP forward-only text conditioning (no language head or KV cache)."""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPTokenizer, Qwen3Config
from transformers.masking_utils import create_causal_mask
from transformers.modeling_attn_mask_utils import _create_4d_causal_attention_mask, _prepare_4d_attention_mask
from transformers.models.clip.tokenization_clip import BasicTokenizer

from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight
from lightx2v.utils.registry_factory import ROPE_REGISTER


class CLIPTextInfer:
    def __init__(self, config):
        activations = {"quick_gelu": lambda x: x * torch.sigmoid(1.702 * x), "gelu": F.gelu}
        if config["hidden_act"] not in activations:
            raise ValueError(f"Unsupported CLIP activation: {config['hidden_act']}")
        self.activation = activations[config["hidden_act"]]
        # Older CLIP configurations use EOS=2 while the tokenizer uses 49407.
        eos = config["eos_token_id"]
        self.eos_positions = (lambda ids: ids.argmax(-1)) if eos == 2 else (lambda ids: (ids == eos).int().argmax(-1))
        self.config = config
        self.attention = TorchSDPAWeight()

    def infer(self, w, position_embedding, ids, attention_mask):
        cfg = self.config
        x = w["text_model.embeddings.token_embedding"].apply(ids)
        x = x + position_embedding[: ids.shape[1]]
        # Match upstream CLIP's explicit additive causal and padding masks.
        mask = _create_4d_causal_attention_mask(ids.shape, x.dtype, device=x.device)
        mask = _prepare_4d_attention_mask(attention_mask, x.dtype) + mask
        heads = cfg["num_attention_heads"]
        b, n, c = x.shape
        for i in range(cfg["num_hidden_layers"]):
            p = f"text_model.encoder.layers.{i}"
            y = w[p + ".layer_norm1"](x)
            q, k, v = [w[p + ".self_attn." + t + "_proj"](y).reshape(b, n, heads, c // heads) for t in ("q", "k", "v")]
            y = self.attention.apply(q, k, v, attn_mask=mask, causal=False).reshape(b, n, c)
            x = x + w[p + ".self_attn.out_proj"](y)
            y = w[p + ".mlp.fc1"](w[p + ".layer_norm2"](x))
            y = self.activation(y)
            x = x + w[p + ".mlp.fc2"](y)
        x = w["text_model.final_layer_norm"](x)
        return x[torch.arange(b, device=x.device), self.eos_positions(ids)]


class Qwen3TextInfer:
    def __init__(self, config):
        self.config = config
        self.mask_config = Qwen3Config.from_dict(config, attn_implementation="sdpa")
        self.attention = TorchSDPAWeight()
        self.rope = ROPE_REGISTER["torch_real_rope"](layout="split_half", compute_dtype=torch.bfloat16)

    def infer(self, w, ids, padding_mask):
        cfg = self.config
        x = w["model.embed_tokens"].apply(ids)
        b, n, _c = x.shape
        heads, kv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        positions = torch.arange(n, device=x.device, dtype=torch.float32)
        inv = 1 / (cfg["rope_theta"] ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
        phase = positions[:, None] * inv[None]
        phase = torch.cat((phase, phase), dim=-1)
        cos, sin = phase.cos().to(x.dtype)[None, None], phase.sin().to(x.dtype)[None, None]
        cache_position = torch.arange(n, device=x.device)
        mask = create_causal_mask(config=self.mask_config, input_embeds=x, attention_mask=padding_mask, cache_position=cache_position, past_key_values=None, position_ids=cache_position.unsqueeze(0))
        is_causal = n > 1 and mask is None
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            y = w[p + ".input_layernorm"](x)
            q = w[p + ".self_attn.q_proj"](y).reshape(b, n, heads, d)
            k = w[p + ".self_attn.k_proj"](y).reshape(b, n, kv, d)
            v = w[p + ".self_attn.v_proj"](y).reshape(b, n, kv, d).transpose(1, 2)
            q = w[p + ".self_attn.q_norm"](q).transpose(1, 2)
            k = w[p + ".self_attn.k_norm"](k).transpose(1, 2)
            q, k = self.rope.apply(q, k, (cos, sin))
            # Match the released encoder's repeat_kv + contiguous SDPA path.
            # Native GQA with a custom mask selects a different CUDA backend.
            k = k.repeat_interleave(heads // kv, dim=1).contiguous()
            v = v.repeat_interleave(heads // kv, dim=1).contiguous()
            q = q.contiguous()
            y = self.attention.apply(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, causal=is_causal).reshape(b, n, heads * d)
            x = x + w[p + ".self_attn.o_proj"](y)
            y = w[p + ".post_attention_layernorm"](x)
            y = F.silu(w[p + ".mlp.gate_proj"](y)) * w[p + ".mlp.up_proj"](y)
            x = x + w[p + ".mlp.down_proj"](y)
        return w["model.norm"](x)


PROMPT_TEMPLATE_ENCODE_HUMAN_MOTION = """
    Summarize human motion only from the user text for representation: action categories, key body-part movements, order/transitions, trajectory/direction, posture; include style/emotion/speed only if present. Explicitly capture laterality (left/right) when mentioned; do not guess. If multiple actions are described, indicate the count of distinct actions (e.g., actions=3) and their order. Do not invent missing info. Keep one concise paragraph.
"""


def load_clip_tokenizer(path, cleanup):
    tokenizer = CLIPTokenizer.from_pretrained(path, local_files_only=True)
    if cleanup == "basic":
        # HY-Motion's released requirements do not install ftfy. Transformers
        # then uses this exact fallback. Make it independent of other models'
        # optional packages, especially for curly quotes and Unicode text.
        tokenizer.fix_text = None
        tokenizer.nlp = BasicTokenizer(strip_accents=False, do_split_on_punc=False)
    elif cleanup == "ftfy":
        if tokenizer.fix_text is None:
            raise ImportError("clip_text_cleanup=ftfy requires the ftfy package")
    else:
        raise ValueError("clip_text_cleanup must be basic or ftfy")
    return tokenizer


class HYTextEncoder:
    def __init__(self, weights, text_encoder_cfg, clip_text_cleanup, device):
        self.device = device
        self.max_length = text_encoder_cfg.get("max_length_llm", 128)
        self.tokenizer = AutoTokenizer.from_pretrained(weights.qwen_path, padding_side="right", local_files_only=True)
        self.clip_tokenizer = load_clip_tokenizer(weights.clip_path, clip_text_cleanup)
        marker = "<BOC>"
        full = self.tokenizer(self.format(marker), return_tensors="pt", add_special_tokens=True).input_ids[0].tolist()
        needle = self.tokenizer(marker, add_special_tokens=False).input_ids
        self.crop_start = next((i for i in range(len(full) - len(needle) + 1) if full[i : i + len(needle)] == needle), None)
        if self.crop_start is None:
            raise ValueError("The Qwen tokenizer/chat template does not preserve the HY-Motion conditioning boundary <BOC>")
        self.qwen_infer = Qwen3TextInfer(weights.qwen_config)
        self.clip_infer = CLIPTextInfer(weights.clip_config)

    def format(self, text):
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": PROMPT_TEMPLATE_ENCODE_HUMAN_MOTION}, {"role": "user", "content": text}], tokenize=False, add_generation_prompt=False, enable_thinking=False
        )

    def infer(self, weights, texts):
        batch = self.tokenizer([self.format(t) for t in texts], truncation=True, max_length=self.max_length + self.crop_start, padding="max_length", return_attention_mask=True, return_tensors="pt")
        ids, mask = batch.input_ids.to(self.device), batch.attention_mask.to(self.device)
        context = self.qwen_infer.infer(weights.qwen, ids, mask)[:, self.crop_start : self.crop_start + self.max_length].contiguous()
        lengths = (mask.sum(-1) - self.crop_start).clamp(min=0, max=self.max_length)
        clip_batch = self.clip_tokenizer(texts, truncation=True, max_length=weights.clip_config["max_position_embeddings"], padding=True, return_attention_mask=True, return_tensors="pt")
        pooled = self.clip_infer.infer(weights.clip, weights.clip_positions, clip_batch.input_ids.to(self.device), clip_batch.attention_mask.to(self.device))
        return pooled.unsqueeze(1), context, lengths
