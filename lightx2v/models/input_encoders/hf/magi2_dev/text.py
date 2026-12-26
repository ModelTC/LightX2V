# SPDX-License-Identifier: Apache-2.0
"""Text-only MAGI-2 conditioning with the Qwen3.5-27B language backbone."""

from __future__ import annotations

import torch

# The conditioning instructions are part of the MAGI-2 input, even without references.
_RULES = "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n" "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n" "请结合参考素材理解后面的 User Prompt。\n\n"
_MAX_PROMPT_TOKENS = 16384
_FEATURE_LAYER = 61


def _prompt_ids(tokenizer, prompt: str) -> tuple[list[int], int]:
    """Build the no-reference user turn, preserving the raw prompt's whitespace."""

    def ids(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    tokens = ids(prompt)
    if len(tokens) > _MAX_PROMPT_TOKENS:
        raise ValueError(f"MAGI-2 supports up to {_MAX_PROMPT_TOKENS} prompt tokens, got {len(tokens)}")
    # Encode the delimiter separately so it cannot merge with the first prompt token.
    # The trailing end-of-turn and newline are included in MAGI-2's feature suffix.
    prefix = ids("<|im_start|>user\n" + _RULES + "User Prompt:") + ids("\n")
    return prefix + tokens + ids("<|im_end|>\n"), len(prefix)


@torch.inference_mode()
def encode_prompt(ckpt_dir: str, prompt: str, device: torch.device) -> torch.Tensor:
    """Return unnormalized [prompt_tokens + 2, 5120] BF16 features on the host."""
    from transformers import AutoTokenizer, Qwen3_5Model

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)
    ids, start = _prompt_ids(tokenizer, prompt)
    text = Qwen3_5Model.from_pretrained(ckpt_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").language_model
    if len(text.layers) != 64 or text.config.hidden_size != 5120:
        raise ValueError("MAGI-2 requires Qwen3.5-27B with 64 decoder layers and hidden size 5120")

    # The native encoder uses hidden_states[-3]. Stop after layer 61 (zero-based)
    # and bypass the final RMSNorm to avoid retaining all layers' activations.
    text.layers = text.layers[: _FEATURE_LAYER + 1]
    text.config.num_hidden_layers = len(text.layers)
    text.config.layer_types = text.config.layer_types[: len(text.layers)]
    text.norm = torch.nn.Identity()
    text.eval().requires_grad_(False).to(device)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    result = text(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False)
    features = result.last_hidden_state[0, start:].to(device="cpu", dtype=torch.bfloat16, copy=True)
    if not torch.isfinite(features).all():
        raise ValueError("Qwen3.5 returned nonfinite MAGI-2 prompt features")
    return features
