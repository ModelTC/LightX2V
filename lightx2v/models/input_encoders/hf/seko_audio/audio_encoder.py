import torch
from loguru import logger
from transformers import AutoConfig, AutoFeatureExtractor, AutoModel

from lightx2v.utils.envs import GET_DTYPE
from lightx2v_platform.base.global_var import AI_DEVICE


class SekoAudioEncoderModel:
    def __init__(self, model_path, audio_sr, cpu_offload, dummy_model=False):
        self.model_path = model_path
        self.audio_sr = audio_sr
        self.cpu_offload = cpu_offload
        self.dummy_model = dummy_model
        if self.cpu_offload:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(AI_DEVICE)
        self.load()

    def load(self):
        self.audio_feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_path)
        if self.dummy_model:
            logger.info("[DummyModel] Skipping audio encoder weight loading, using random init from config")
            config = AutoConfig.from_pretrained(self.model_path)
            self.audio_feature_encoder = AutoModel.from_config(config)
        else:
            self.audio_feature_encoder = AutoModel.from_pretrained(self.model_path)
        self.audio_feature_encoder.to(self.device)
        self.audio_feature_encoder.eval()
        self.audio_feature_encoder.to(GET_DTYPE())

    def to_cpu(self):
        self.audio_feature_encoder = self.audio_feature_encoder.to("cpu")

    def to_cuda(self):
        self.audio_feature_encoder = self.audio_feature_encoder.to(AI_DEVICE)

    @torch.no_grad()
    def infer(self, audio_segment):
        audio_feat = self.audio_feature_extractor(audio_segment, sampling_rate=self.audio_sr, return_tensors="pt").input_values.to(AI_DEVICE).to(dtype=GET_DTYPE())
        if self.cpu_offload:
            self.audio_feature_encoder = self.audio_feature_encoder.to(AI_DEVICE)
        audio_feat = self.audio_feature_encoder(audio_feat, return_dict=True).last_hidden_state
        if self.cpu_offload:
            self.audio_feature_encoder = self.audio_feature_encoder.to("cpu")
        return audio_feat

    @torch.no_grad()
    def infer_causal(self, audio_segment, sliding_processor):
        if audio_segment.dim() == 1:
            audio_segment = audio_segment.unsqueeze(0)
        if self.cpu_offload:
            self.audio_feature_encoder = self.audio_feature_encoder.to(AI_DEVICE)
        audio_feat = sliding_processor.preprocess(
            audio_preprocessor=self.audio_feature_extractor,
            audio_encoder=self.audio_feature_encoder,
            audio_array=audio_segment,
            device=AI_DEVICE,
            dtype=GET_DTYPE(),
        )
        if self.cpu_offload:
            self.audio_feature_encoder = self.audio_feature_encoder.to("cpu")
        return audio_feat
