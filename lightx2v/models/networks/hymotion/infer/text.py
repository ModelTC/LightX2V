"""Qwen3/CLIP forward-only text conditioning (no language head or KV cache)."""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPTokenizer
from transformers.models.clip.tokenization_clip import BasicTokenizer

from lightx2v.utils.registry_factory import ROPE_REGISTER

from .attention import Attention


class CLIPTextInfer:
    def __init__(self, config):
        self.config = config
        self.attention = Attention()

    def infer(self, w, ids):
        cfg = self.config
        x = w.embedding("text_model.embeddings.token_embedding").apply(ids)
        x = x + w.tensor("text_model.embeddings.position_embedding.weight")[: ids.shape[1]]
        penultimate = None
        heads = cfg["num_attention_heads"]
        b, n, c = x.shape
        for i in range(cfg["num_hidden_layers"]):
            if i == cfg["num_hidden_layers"] - 1:
                penultimate = x
            p = f"text_model.encoder.layers.{i}"
            y = w.norm(p + ".layer_norm1", cfg["layer_norm_eps"])(x)
            q, k, v = [w.linear(p + ".self_attn." + t + "_proj")(y).reshape(b, n, heads, c // heads).transpose(1, 2) for t in ("q", "k", "v")]
            y = self.attention(q, k, v, causal=True).transpose(1, 2).reshape(b, n, c)
            x = x + w.linear(p + ".self_attn.out_proj")(y)
            y = w.linear(p + ".mlp.fc1")(w.norm(p + ".layer_norm2", cfg["layer_norm_eps"])(x))
            y = y * torch.sigmoid(1.702 * y) if cfg["hidden_act"] == "quick_gelu" else F.gelu(y)
            x = x + w.linear(p + ".mlp.fc2")(y)
        x = w.norm("text_model.final_layer_norm", cfg["layer_norm_eps"])(x)
        # Legacy CLIP configs use eos_token_id=2 but tokenizer EOS=49407.
        positions = ids.argmax(-1) if cfg["eos_token_id"] == 2 else (ids == cfg["eos_token_id"]).int().argmax(-1)
        pooled = x[torch.arange(b, device=x.device), positions]
        if "text_projection.weight" in w.tensors:
            pooled = w.linear("text_projection")(pooled)
        return penultimate, pooled


class Qwen3TextInfer:
    def __init__(self, config):
        self.config = config
        self.attention = Attention()
        self.rope = ROPE_REGISTER["torch_real_rope"](layout="split_half", compute_dtype=torch.bfloat16)

    def infer(self, w, ids, padding_mask):
        cfg = self.config
        x = w.embedding("model.embed_tokens").apply(ids)
        b, n, _c = x.shape
        heads, kv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        positions = torch.arange(n, device=x.device, dtype=torch.float32)
        inv = 1 / (cfg["rope_theta"] ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
        phase = positions[:, None] * inv[None]
        phase = torch.cat((phase, phase), dim=-1)
        cos, sin = phase.cos().to(x.dtype)[None, None], phase.sin().to(x.dtype)[None, None]
        causal = torch.ones(n, n, device=x.device, dtype=torch.bool).tril()
        allowed = causal[None, None] & padding_mask[:, None, None, :].bool()
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            y = w.rms(p + ".input_layernorm", cfg["rms_norm_eps"])(x)
            q = w.linear(p + ".self_attn.q_proj")(y).reshape(b, n, heads, d)
            k = w.linear(p + ".self_attn.k_proj")(y).reshape(b, n, kv, d)
            v = w.linear(p + ".self_attn.v_proj")(y).reshape(b, n, kv, d).transpose(1, 2)
            q = w.rms(p + ".self_attn.q_norm", cfg["rms_norm_eps"])(q).transpose(1, 2)
            k = w.rms(p + ".self_attn.k_norm", cfg["rms_norm_eps"])(k).transpose(1, 2)
            q, k = self.rope.apply(q, k, (cos, sin))
            # Match the released encoder's repeat_kv + contiguous SDPA path.
            # Native GQA with a custom mask selects a different CUDA backend.
            k = k.repeat_interleave(heads // kv, dim=1).contiguous()
            v = v.repeat_interleave(heads // kv, dim=1).contiguous()
            q = q.contiguous()
            y = self.attention(q, k, v, mask=allowed).transpose(1, 2).reshape(b, n, heads * d)
            x = x + w.linear(p + ".self_attn.o_proj")(y)
            y = w.rms(p + ".post_attention_layernorm", cfg["rms_norm_eps"])(x)
            y = F.silu(w.linear(p + ".mlp.gate_proj")(y)) * w.linear(p + ".mlp.up_proj")(y)
            x = x + w.linear(p + ".mlp.down_proj")(y)
        return w.rms("model.norm", cfg["rms_norm_eps"])(x)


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
        clip_batch = self.clip_tokenizer(texts, truncation=True, max_length=weights.clip_config["max_position_embeddings"], padding=True, return_tensors="pt")
        _, pooled = self.clip_infer.infer(weights.clip, clip_batch.input_ids.to(self.device))
        return pooled.unsqueeze(1), context, lengths
