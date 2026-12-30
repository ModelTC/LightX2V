import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


class ZImageConditionEncoder:
    """Frozen text-only Student and GT-conditioned Teacher encoders."""

    def __init__(self, text_encoder, tokenizer, vlm_path, device, dtype):
        self.device = device
        self.dtype = dtype
        self.tokenizer = tokenizer
        self.processor = AutoProcessor.from_pretrained(vlm_path, min_pixels=512**2, max_pixels=768**2)
        vlm = AutoModelForImageTextToText.from_pretrained(vlm_path)
        # The teacher keeps the VLM vision tower but uses the student's entire language backbone.
        language = vlm.model.language_model
        source = text_encoder.state_dict()
        language.load_state_dict({key: source[key] for key in language.state_dict()}, strict=True)
        self.text_encoder = text_encoder.requires_grad_(False).eval().to(device=device, dtype=dtype)
        self.vlm = vlm.requires_grad_(False).eval().to(device=device, dtype=dtype)

    def encode_student(self, prompts):
        texts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            for prompt in prompts
        ]
        tokens = self.tokenizer(texts, padding="max_length", max_length=512, truncation=True, return_tensors="pt")
        mask = tokens.attention_mask.to(self.device).bool()
        hidden = self.text_encoder(input_ids=tokens.input_ids.to(self.device), attention_mask=mask, output_hidden_states=True).hidden_states[-2]
        return [row[valid] for row, valid in zip(hidden, mask)]

    def _teacher(self, prompt, image):
        content = [{"type": "image", "image": image}, {"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], padding=True, truncation=True, return_tensors="pt", do_rescale=False)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        hidden = self.vlm(**inputs, output_hidden_states=True, return_dict=True, use_cache=False).hidden_states[-2]
        return hidden[0][inputs["attention_mask"][0].bool()][:1024].to(dtype=self.dtype)

    def encode_teacher(self, prompts, images):
        if images.ndim != 4 or len(prompts) != images.shape[0]:
            raise ValueError("Expected one BCHW image batch with one prompt per image.")
        return [self._teacher(prompt, image) for prompt, image in zip(prompts, (images + 1) / 2)]

    @torch.no_grad()
    def encode(self, prompts, images):
        return self.encode_student(prompts), self.encode_teacher(prompts, images)
