"""Official PickScore logits for images, averaged over evenly spaced video frames."""

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image


class PickScore:
    def __init__(self, model, processor, *, device="cuda:0", max_frames=8):
        if max_frames < 1:
            raise ValueError("PickScore max_frames must be positive")
        self.model_path = Path(model)
        self.processor_path = Path(processor)
        self.device = torch.device(device)
        self.max_frames = max_frames

    def load(self):
        if hasattr(self, "model"):
            return
        from transformers import AutoProcessor, CLIPModel

        self.processor = AutoProcessor.from_pretrained(self.processor_path, local_files_only=True, use_fast=False)
        self.model = (
            CLIPModel.from_pretrained(
                self.model_path,
                local_files_only=True,
                torch_dtype=torch.float32,
                use_safetensors=True,
            )
            .eval()
            .to(self.device)
        )

    @torch.inference_mode()
    def score(self, video, prompt):
        # The HTTP service receives one lossless [T, C, H, W] tensor per sample.
        count = min(len(video), self.max_frames)
        indices = torch.linspace(0, len(video) - 1, count).round().long() if count > 1 else [(len(video) - 1) // 2]
        frames = [Image.fromarray(frame.permute(1, 2, 0).numpy()) for frame in video[indices]]
        return self._score_frames(frames, prompt)

    @torch.inference_mode()
    def score_image(self, image, prompt):
        return self._score_frames([image], prompt)

    def _score_frames(self, frames, prompt):
        image_inputs = self.processor(images=frames, return_tensors="pt").to(self.device)
        text_inputs = self.processor(text=[prompt], padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        image_features = self.model.get_image_features(**image_inputs)
        text_features = self.model.get_text_features(**text_inputs)
        # Transformers 5 returns the projected embeddings in pooler_output.
        image_features = F.normalize(getattr(image_features, "pooler_output", image_features).float(), dim=-1)
        text_features = F.normalize(getattr(text_features, "pooler_output", text_features).float(), dim=-1)
        # Keep the pre-softmax logit so independent reward calls remain comparable.
        logits = self.model.logit_scale.float().exp() * (image_features @ text_features.T)
        return logits.mean().item()
