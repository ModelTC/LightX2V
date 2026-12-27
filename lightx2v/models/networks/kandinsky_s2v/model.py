import math

import torch
import torch.distributed as dist

from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.networks.kandinsky_s2v.infer.offload_transformer_infer import KandinskyS2VOffloadTransformerInfer
from lightx2v.models.networks.kandinsky_s2v.infer.post_infer import KandinskyS2VPostInfer
from lightx2v.models.networks.kandinsky_s2v.infer.pre_infer import KandinskyS2VPreInfer
from lightx2v.models.networks.kandinsky_s2v.infer.transformer_infer import KandinskyS2VTransformerInfer
from lightx2v.models.networks.kandinsky_s2v.weights import KandinskyS2VPostWeights, KandinskyS2VPreWeights, KandinskyS2VTransformerWeights
from lightx2v.utils.envs import GET_DTYPE


class KandinskyS2VModel(BaseTransformerModel):
    """Kandinsky S2V DiT. One forward denoises one chunk of latents given its conditions and FramePack memory.

    Under CPU offload only the visual blocks stream from the CPU; the embeddings, the text and speech towers and the
    output layer stay on the device.
    """

    pre_weight_class = KandinskyS2VPreWeights
    transformer_weight_class = KandinskyS2VTransformerWeights
    post_weight_class = KandinskyS2VPostWeights

    def __init__(self, model_path, config, device):
        super().__init__(model_path, config, device)
        # The checkpoint keeps these in FP32 and the reference computes them in FP32.
        self.sensitive_layer = {"time_embeddings", "modulation", "norm"}
        self._init_infer_class()
        self._init_weights()
        self._init_infer()
        if self.cpu_offload:
            self.pre_weight.to_cuda()
            self.post_weight.to_cuda()

    def _init_infer_class(self):
        self.pre_infer_class = KandinskyS2VPreInfer
        self.transformer_infer_class = KandinskyS2VOffloadTransformerInfer if self.cpu_offload else KandinskyS2VTransformerInfer
        self.post_infer_class = KandinskyS2VPostInfer

    def _init_infer(self):
        self.pre_infer = self.pre_infer_class(self.config, self.seq_p_group)
        self.transformer_infer = self.transformer_infer_class(self.config, self.seq_p_group)
        self.post_infer = self.post_infer_class(self.config)
        if self.cpu_offload:
            self._init_offload_manager()

    @torch.no_grad()
    def _infer_cond_uncond(self, inputs, infer_condition=True):
        if not infer_condition:
            # Joint text and speech CFG keeps the same reference, memory and noisy latents.
            inputs = dict(
                inputs,
                prompt_embeds=inputs["negative_prompt_embeds"],
                pooled_prompt_embeds=inputs["negative_pooled_prompt_embeds"],
                audio=torch.zeros_like(inputs["audio"]),
            )
        latents = self.scheduler.latents.to(GET_DTYPE())
        pre_infer_out = self.pre_infer.infer(self.pre_weight, latents, self.scheduler.timestep_input, inputs)
        x = self.transformer_infer.infer(self.transformer_weights, pre_infer_out)
        if self.seq_p_group is not None:
            x = self._seq_parallel_post_process(x)
        visual = x[pre_infer_out.seq_len - math.prod(pre_infer_out.visual_shape) : pre_infer_out.seq_len]
        return self.post_infer.infer(self.post_weight, visual, pre_infer_out)

    @torch.no_grad()
    def _seq_parallel_pre_process(self, pre_infer_out):
        # The pre-infer builds the packed sequence and keeps this rank's shard.
        return pre_infer_out

    @torch.no_grad()
    def _seq_parallel_post_process(self, x):
        gathered = [torch.empty_like(x) for _ in range(dist.get_world_size(self.seq_p_group))]
        dist.all_gather(gathered, x, group=self.seq_p_group)
        return torch.cat(gathered)

    @torch.no_grad()
    def infer(self, inputs):
        prediction = self._infer_cond_uncond(inputs)
        scale = self.config["guidance_scale"]
        if scale != 1.0:
            negative = self._infer_cond_uncond(inputs, infer_condition=False)
            # Diffusers combines the predictions in model dtype before the FP32 Euler update.
            prediction = negative + scale * (prediction - negative)
        self.scheduler.noise_pred = prediction
