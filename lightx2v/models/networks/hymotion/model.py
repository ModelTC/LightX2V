import torch

from lightx2v.models.networks.base_model import BaseTransformerModel

from .infer.motion import HYMotionTransformerInfer
from .infer.text import encode_text
from .weights.loader import load_hymotion


class HYMotionModel(BaseTransformerModel):
    def __init__(self, config):
        super().__init__(config["model_path"], config, torch.device("cuda"), model_type="hymotion")
        self._init_infer_class()
        self._init_weights()
        self._init_infer()

    def _init_infer_class(self):
        self.transformer_infer_class = HYMotionTransformerInfer

    def _init_weights_impl(self, weight_dict=None):
        # The released checkpoint includes motion buffers as well as DiT weights.
        if weight_dict is not None:
            raise NotImplementedError("HY-Motion loads its native checkpoint through model_path")
        self.weights, self.text_weights = load_hymotion(self.config)

    def _init_infer(self):
        self.transformer_infer = self.transformer_infer_class()

    def _infer_cond_uncond(self, inputs):
        # The native sampler batches conditional and null-text inputs together.
        return self.transformer_infer.infer(self.weights.motion_transformer, inputs)

    def _seq_parallel_pre_process(self, pre_infer_out):
        raise NotImplementedError("HY-Motion supports single-device inference only")

    def _seq_parallel_post_process(self, x):
        raise NotImplementedError("HY-Motion supports single-device inference only")

    @torch.no_grad()
    def infer(self, inputs):
        return self._infer_cond_uncond(inputs)

    def generate(self, prompt, seed, num_frames, steps, cfg_scale):
        if not isinstance(num_frames, int) or not 0 < num_frames < 5000:
            raise ValueError("HY-Motion requires an integer frame count in [1,4999]")
        # The released pipeline clamps short/long requests to 20–360 frames.
        # Keep that behavior instead of rejecting valid native inputs here.
        vtxt, ctxt, length = encode_text(self.text_weights, [prompt])
        self.weights.validation_steps = steps
        hidden = {"text_vec_raw": vtxt, "text_ctxt_raw": ctxt, "text_ctxt_raw_length": length}
        return self.weights.generate(prompt, [seed], num_frames / 30, cfg_scale=cfg_scale, hidden_state_dict=hidden, length=num_frames, infer_fn=self.infer)
