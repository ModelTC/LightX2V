from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3VLModel

from lightx2v.utils.envs import GET_DTYPE
from lightx2v_platform.base.global_var import AI_DEVICE


class IdeogramTextEncoder:
    layers = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)

    def __init__(self, config):
        path = Path(config["model_path"])
        self.tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer")
        self.model = Qwen3VLModel.from_pretrained(path / "text_encoder", dtype=GET_DTYPE()).language_model
        # The DiT consumes the last decoder output before the final RMSNorm.
        self.model.norm = torch.nn.Identity()
        self.model.to(AI_DEVICE).eval()

    def infer(self, prompt, task):
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
        if task == "t2i":
            text += "<|im_start|>assistant\n"
        ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        if ids.shape[1] > 2048:
            raise ValueError("Ideogram 4.6 supports up to 2048 tokens including the chat template")
        states = self.model(input_ids=ids.to(AI_DEVICE), output_hidden_states=True, use_cache=False).hidden_states
        return torch.stack([states[i + 1][0] for i in self.layers], dim=-1).flatten(1)
