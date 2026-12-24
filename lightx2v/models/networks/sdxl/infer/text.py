"""Checkpoint-backed CLIP text inference.

The SDXL pipeline passes token IDs without a padding mask.
"""

import torch
import torch.nn.functional as F

from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight


class CLIPTextInfer:
    def __init__(self, config):
        if config["hidden_act"] not in ("quick_gelu", "gelu"):
            raise ValueError(f"Unsupported CLIP activation: {config['hidden_act']}")
        self.config = config
        self.attention = TorchSDPAWeight()

    def infer(self, w, ids, clip_skip=0):
        cfg = self.config
        x = w.embedding("text_model.embeddings.token_embedding").apply(ids)
        x = x + w.tensors["text_model.embeddings.position_embedding.weight"][: ids.shape[1]]
        selected_layer = cfg["num_hidden_layers"] - 1 - clip_skip
        if not 0 <= selected_layer < cfg["num_hidden_layers"]:
            raise ValueError("clip_skip exceeds the CLIP encoder depth")
        heads = cfg["num_attention_heads"]
        b, n, c = x.shape
        for i in range(cfg["num_hidden_layers"]):
            if i == selected_layer:
                hidden = x
            p = f"text_model.encoder.layers.{i}"
            y = w.norm(p + ".layer_norm1", cfg["layer_norm_eps"]).apply(x)
            q, k, v = [w.linear(p + ".self_attn." + t + "_proj")(y).reshape(b, n, heads, c // heads) for t in ("q", "k", "v")]
            y = self.attention.apply(q, k, v, causal=True).reshape(b, n, c)
            x = x + w.linear(p + ".self_attn.out_proj")(y)
            y = w.linear(p + ".mlp.fc1")(w.norm(p + ".layer_norm2", cfg["layer_norm_eps"]).apply(x))
            y = y * torch.sigmoid(1.702 * y) if cfg["hidden_act"] == "quick_gelu" else F.gelu(y)
            x = x + w.linear(p + ".mlp.fc2")(y)
        x = w.norm("text_model.final_layer_norm", cfg["layer_norm_eps"]).apply(x)
        # Legacy CLIP configs use eos_token_id=2 but tokenizer EOS=49407.
        positions = ids.argmax(-1) if cfg["eos_token_id"] == 2 else (ids == cfg["eos_token_id"]).int().argmax(-1)
        pooled = x[torch.arange(b, device=x.device), positions]
        if "text_projection.weight" in w.tensors:
            pooled = w.linear("text_projection")(pooled)
        return hidden, pooled
