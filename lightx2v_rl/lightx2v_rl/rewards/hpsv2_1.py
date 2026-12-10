"""HPSv2.1 raw CLIP preference scores using the released full checkpoint."""

from pathlib import Path

import torch
from PIL import Image

from .hpsv3 import aggregate_frame_scores


class HPSv21Scorer:
    def __init__(self, checkpoint, *, device, frame_chunk_size=16):
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        self.frame_chunk_size = frame_chunk_size
        self.model = None

    def load(self):
        if self.model is not None:
            return
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Missing HPSv2.1 checkpoint: {self.checkpoint}")
        from open_clip import create_model_and_transforms, get_tokenizer
        from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD

        model, _, preprocess = create_model_and_transforms(
            "ViT-H-14",
            pretrained=None,
            image_mean=OPENAI_DATASET_MEAN,
            image_std=OPENAI_DATASET_STD,
            output_dict=True,
        )
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        model.load_state_dict(state, strict=True)
        self.preprocess = preprocess
        self.tokenizer = get_tokenizer("ViT-H-14")
        self.model = model.requires_grad_(False).eval().to(self.device)

    @torch.inference_mode()
    def score(self, video, prompt):
        self.load()
        scores = []
        for chunk in video.split(self.frame_chunk_size or len(video)):
            frames = chunk.permute(0, 2, 3, 1).contiguous().numpy()
            pixels = torch.stack([self.preprocess(Image.fromarray(frame)) for frame in frames]).to(self.device)
            tokens = self.tokenizer([prompt] * len(chunk)).to(self.device)
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                features = self.model(pixels, tokens)
                paired = (features["image_features"] @ features["text_features"].T).diagonal()
            scores.extend(paired.float().cpu().tolist())
        return aggregate_frame_scores(scores)
