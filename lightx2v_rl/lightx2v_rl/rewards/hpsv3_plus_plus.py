"""Offline HPSv3++ inference using the authors' Qwen3-VL FiLM model."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from PIL import Image

from .common import validate_hps_iteration
from .hpsv3 import HPSv3Scorer, aggregate_frame_scores


class HPSv3PlusPlusScorer(HPSv3Scorer):
    def __init__(self, base_model, checkpoint, source, **options):
        super().__init__(base_model, checkpoint, **options)
        self.source = Path(source)

    def _load(self):
        if self._model is not None:
            return
        if not self.base_model_path.is_dir() or not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"HPSv3++ requires {self.base_model_path} and {self.checkpoint_path}")
        model_source = self.source / "hpsv3/model/qwen3vl_rm.py"
        if not model_source.is_file():
            raise FileNotFoundError(f"Missing HPSv3++ official source: {self.source}")

        from transformers import AutoProcessor

        # The official model file is self-contained. Load it without importing
        # the package initializer, which imports its training stack.
        spec = spec_from_file_location("hpsv3_plus_plus_model", model_source)
        module = module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(spec.name, None)
            raise

        processor = AutoProcessor.from_pretrained(self.base_model_path, padding_side="right", local_files_only=True)
        tokenizer = processor.tokenizer
        tokenizer.add_special_tokens({"additional_special_tokens": ["<|Reward|>"]})
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        model = module.Qwen3VLRewardModelFiLMHybrid.from_pretrained(
            self.base_model_path,
            output_dim=2,
            reward_token="special",
            special_token_ids=tokenizer.convert_tokens_to_ids(["<|Reward|>"]),
            rm_head_type="ranknet",
            cond_dim=256,
            dtype=dtype,
            attn_implementation=self.attn_implementation,
            use_cache=False,
            local_files_only=True,
        )
        model.resize_token_embeddings(len(tokenizer))
        model.to(dtype=dtype)
        for name in ("rm_head", "cond_encoder", "film_gen"):
            getattr(model, name).float()
        model.config.tokenizer_padding_side = tokenizer.padding_side
        model.config.pad_token_id = tokenizer.pad_token_id
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
        self._processor = processor
        self._model = model.requires_grad_(False).eval().to(self.device)

    def _instruction(self, prompt):
        from ._vendor.hpsv3.prompt import INSTRUCTION, PROMPT_WITH_SPECIAL_TOKEN

        # HPSv3++ uses the same visual rubric and reward token, with the original
        # prompt at the end of the rubric and no separate Text Alignment section.
        rubric = INSTRUCTION.split("\n\n**Text Alignment:**", 1)[0]
        return rubric + f"\nTextual prompt - {prompt}\n\n\n" + PROMPT_WITH_SPECIAL_TOKEN

    def score(self, video, prompt, *, iter_step=0.0):
        iter_step = validate_hps_iteration(iter_step)
        frames = video.permute(0, 2, 3, 1).contiguous().numpy()
        return aggregate_frame_scores(self._score_frames([Image.fromarray(frame) for frame in frames], prompt, iter_step=iter_step))
