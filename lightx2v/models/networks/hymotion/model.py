import torch

from lightx2v.models.networks.base_model import BaseTransformerModel

from .infer.hymotion_mmdit import infer_transformer
from .infer.motion import generate_motion
from .infer.post_infer import decode_motion_from_latent
from .infer.text import HYTextEncoder
from .weights.loader import load_hymotion
from .weights.operators import preserve_native_precision


class HYMotionModel(BaseTransformerModel):
    def __init__(self, config, device):
        super().__init__(config["model_path"], config, device, model_type="hymotion")
        self._init_infer_class()
        self._init_weights()
        self._init_infer()

    def _init_infer_class(self):
        self.pre_infer_class = HYTextEncoder
        self.transformer_infer = infer_transformer
        self.post_infer = decode_motion_from_latent

    def _init_weights_impl(self, weight_dict=None):
        # The released checkpoint includes motion buffers as well as DiT weights.
        if weight_dict is not None:
            raise NotImplementedError("HY-Motion loads its native checkpoint through model_path")
        self.weights, self.text_weights = load_hymotion(self.config, self.device)

    def _init_infer(self):
        self.pre_infer = self.pre_infer_class(self.text_weights, self.weights.text_encoder_cfg, self.config.get("clip_text_cleanup", "basic"), device=self.device)

    def _seq_parallel_pre_process(self, pre_infer_out):
        raise NotImplementedError("HY-Motion supports single-device inference only")

    def _seq_parallel_post_process(self, x):
        raise NotImplementedError("HY-Motion supports single-device inference only")

    @torch.no_grad()
    def infer(self, inputs):
        # Matrix/attention work is BF16; integration and guidance stay FP32.
        with torch.autocast(inputs["x"].device.type, dtype=torch.bfloat16):
            prediction = self.transformer_infer(self.weights.motion_transformer, **dict(inputs, x=inputs["x"].to(torch.bfloat16)))
        return prediction.float()

    # Native sampling batches conditional and null-text inputs in one call.
    _infer_cond_uncond = infer

    @preserve_native_precision
    def generate(self, prompt, seeds, num_frames, steps=None, cfg_scale=None, use_special_game_feat=False, hidden_state_dict=None):
        if not isinstance(num_frames, int) or not 0 < num_frames < 5000:
            raise ValueError("HY-Motion requires an integer frame count in [1,4999]")
        if isinstance(seeds, int):
            seeds = [seeds]
        texts = [prompt] * len(seeds) if isinstance(prompt, str) else prompt
        if len(texts) != len(seeds) or not seeds:
            raise ValueError("Provide one prompt per seed, or one prompt shared by a nonempty seed list")
        if hidden_state_dict is None:
            vtxt, ctxt, length = self.pre_infer.infer(self.text_weights, texts)
            hidden_state_dict = {"text_vec_raw": vtxt, "text_ctxt_raw": ctxt, "text_ctxt_raw_length": length}
        steps = self.weights.validation_steps if steps is None else steps
        return generate_motion(self.weights, prompt, seeds, num_frames, steps, cfg_scale, hidden_state_dict, self.infer, self.post_infer, use_special_game_feat)
