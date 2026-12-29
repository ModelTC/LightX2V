"""Prompt and speech encoders of Kandinsky S2V: the Qwen2.5-Omni Thinker and the CLIP text model."""

import math
import os

import numpy as np
import torch
from loguru import logger
from transformers import CLIPTextModel, CLIPTokenizer, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

AUDIO_SAMPLE_RATE = 16000
AUDIO_TOKENS_PER_SECOND = 25
AUDIO_TOKEN_TOLERANCE = 0.95
SYSTEM_PROMPT = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
DEFAULT_NEGATIVE_PROMPT = (
    "vivid color tones, static, motionless, frozen, subtitles, text, watermark, low quality, jpeg "
    "artifacts, blurred, malformed anatomy, deformed hands, extra limbs, mutation, disfigured, teeth, "
    "fangs, chaotic background, camera shake, painting, illustration "
)
DEFAULT_PROMPT = (
    "The video presents a stable medium close-up of a subject facing the camera directly. The subject "
    "exhibits natural, lifelike body dynamics: the head and shoulders move fluidly with the rhythm of "
    "speech. The lighting is even, maintaining a balanced natural exposure to clearly define facial "
    "features without washout. Throughout the sequence, the subject engages in continuous speech marked by "
    "precise, high-fidelity articulation. The lips move in a rhythmic, natural pattern: alternating "
    "between brief firm closures and relaxed openings. During these openings, the tips of the upper teeth "
    "are momentarily and realistically visible, exhibiting natural enamel texture. The upper lip lifts "
    "subtly over the teeth during enunciation, while the jaw performs minimal vertical oscillations "
    "synchronized with the speech cadence. Facial micro-expressions are active yet restrained; eyebrows "
    "rise and lower slightly with minute asymmetry. The eyes maintain a steady, engaged gaze forward, "
    "punctuated by smooth, deliberate blinks. "
)


def pad_with_silence(waveform, seconds):
    missing = seconds - waveform.shape[0] / AUDIO_SAMPLE_RATE
    if missing <= 0.01:
        return waveform
    return np.concatenate([waveform, np.zeros(int(missing * AUDIO_SAMPLE_RATE), dtype=waveform.dtype)])


class KandinskyS2VEncoder:
    """Thinker hidden states of the prompt, audio-tower features of the speech and the CLIP pooled prompt.

    Under CPU offload the models wait on the CPU and visit the device for each request.
    """

    def __init__(self, model_path, device, cpu_offload=False):
        self.device = device
        self.cpu_offload = cpu_offload
        load_device = torch.device("cpu") if cpu_offload else device
        self.processor = Qwen2_5OmniProcessor.from_pretrained(os.path.join(model_path, "tokenizer"))
        self.thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(os.path.join(model_path, "text_encoder"), torch_dtype=torch.bfloat16).eval().to(load_device)
        self.clip_tokenizer = CLIPTokenizer.from_pretrained(os.path.join(model_path, "tokenizer_2"))
        self.clip = CLIPTextModel.from_pretrained(os.path.join(model_path, "text_encoder_2"), torch_dtype=torch.bfloat16).eval().to(load_device)
        extractor = self.processor.feature_extractor
        self.max_audio_seconds = extractor.n_samples / extractor.sampling_rate

    def plan_chunks(self, num_samples, chunk_seconds, num_chunks=None):
        """Chunks that cover the track, refused when the speech encoder would truncate them."""
        needed = max(1, math.ceil(num_samples / AUDIO_SAMPLE_RATE / chunk_seconds))
        if num_chunks is None:
            num_chunks = needed
        elif num_chunks > needed:
            # The video is trimmed to the track, so later chunks would be computed and then dropped.
            logger.warning(f"num_chunks={num_chunks} exceeds the {needed} chunk(s) that cover the speech track; generating {needed}")
            num_chunks = needed
        if num_chunks * chunk_seconds > self.max_audio_seconds + 0.01:
            raise ValueError(f"{num_chunks} chunks need {num_chunks * chunk_seconds:g} s of speech, but the speech encoder truncates at {self.max_audio_seconds:g} s")
        return num_chunks

    @torch.no_grad()
    def infer(self, prompt, waveform, seconds, negative_prompt=None):
        """``waveform`` is mono float32 at 16 kHz; it is padded with silence or cut to ``seconds``."""
        try:
            if self.cpu_offload:
                self.thinker.to(self.device)
                self.clip.to(self.device)
            prompt_embeds, audio_embeds = self._encode_omni(prompt, pad_with_silence(waveform, seconds), seconds)
            tensors = {"prompt_embeds": prompt_embeds, "pooled_prompt_embeds": self._encode_clip(prompt), "audio_embeds": audio_embeds}
            if negative_prompt is not None:
                tensors["negative_prompt_embeds"], _ = self._encode_omni(negative_prompt)
                tensors["negative_pooled_prompt_embeds"] = self._encode_clip(negative_prompt)
        finally:
            if self.cpu_offload:
                self.thinker.to("cpu")
                self.clip.to("cpu")
        # The feature extractor truncates beyond its own chunk length, and a short tensor would desync the speech.
        expected = round(seconds * AUDIO_TOKENS_PER_SECOND)
        if audio_embeds.shape[0] < expected * AUDIO_TOKEN_TOLERANCE:
            raise ValueError(f"The speech encoder returned {audio_embeds.shape[0]} tokens for {seconds:.1f} s, expected about {expected}")
        return tensors

    def _encode_omni(self, prompt, waveform=None, seconds=None):
        content = [{"type": "text", "text": prompt}]
        audio = None
        if waveform is not None:
            content.append({"type": "audio", "audio": waveform, "audio_start": 0.0, "audio_end": seconds})
            audio = [waveform[: int(AUDIO_SAMPLE_RATE * seconds)]]
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]
        chat_text = self.processor.apply_chat_template([conversation], add_generation_prompt=False, tokenize=False)
        inputs = self.processor(text=chat_text, audio=audio, return_tensors="pt", padding=True, use_audio_in_video=False)
        inputs = inputs.to(self.device).to(self.thinker.dtype)
        output = self.thinker(**inputs, output_hidden_states=True, return_dict=True)
        prompt_embeds = self._user_text(output.hidden_states[-1], inputs)
        if waveform is None:
            return prompt_embeds, None
        audio_embeds = self.thinker.get_audio_features(inputs["input_features"], inputs["feature_attention_mask"]).last_hidden_state
        return prompt_embeds, audio_embeds

    def _user_text(self, hidden_states, inputs):
        """Hidden states of the user's own text, between the role header and the audio."""
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        seq_len = input_ids.shape[1]
        tokenizer = self.processor.tokenizer
        im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        user_role_len = len(tokenizer("user\n", add_special_tokens=False).input_ids)
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        last_im_start = torch.where(input_ids == im_start_id, positions, -1).max(dim=1).values
        start = (last_im_start + 1 + user_role_len).unsqueeze(1)
        end = torch.where(input_ids == self.thinker.config.audio_start_token_id, positions, seq_len - 2).min(dim=1).values.unsqueeze(1)
        mask = (positions >= start) & (positions < end) & (attention_mask == 1)
        return hidden_states[mask]

    def _encode_clip(self, prompt):
        inputs = self.clip_tokenizer([prompt], max_length=77, truncation=True, add_special_tokens=True, padding="max_length", return_tensors="pt").to(self.device)
        return self.clip(**inputs)["pooler_output"]
