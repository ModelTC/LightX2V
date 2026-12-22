import torch
import torch.distributed as dist
import torch.nn.functional as F

from lightx2v.models.networks.base_model import BaseTransformerModel

from .infer import MossPostInfer, MossPreInfer, MossTransformerInfer
from .weights import MossPostWeights, MossPreWeights, MossTransformerWeights


class MossImageModel(BaseTransformerModel):
    pre_weight_class = MossPreWeights
    transformer_weight_class = MossTransformerWeights
    post_weight_class = MossPostWeights

    def __init__(self, model_path, config, device):
        super().__init__(model_path, config, device)
        self._init_infer_class()
        self._init_weights()
        self._init_infer()

    def _init_infer_class(self):
        self.pre_infer_class = MossPreInfer
        self.transformer_infer_class = MossTransformerInfer
        self.post_infer_class = MossPostInfer

    def _init_infer(self):
        self.pre_infer = self.pre_infer_class(self.config)
        self.transformer_infer = self.transformer_infer_class(self.config)
        self.post_infer = self.post_infer_class()

    def _seq_parallel_pre_process(self, x, rope):
        size = dist.get_world_size(self.seq_p_group)
        rank = dist.get_rank(self.seq_p_group)
        padding = -len(x) % size

        def shard(tensor):
            return F.pad(tensor, (0, 0, 0, padding)).chunk(size)[rank]

        return shard(x), tuple(shard(t) for t in rope)

    def _seq_parallel_post_process(self, x):
        output = torch.empty((dist.get_world_size(self.seq_p_group) * x.shape[0], x.shape[1]), device=x.device, dtype=x.dtype)
        dist.all_gather_into_tensor(output, x.contiguous(), group=self.seq_p_group)
        return output

    def _infer_cond_uncond(self, image, time, modulation, condition, skip_layers=()):
        text, rope = condition
        x = torch.cat((image, text))
        valid_len = len(x)
        if self.seq_p_group is not None:
            x, rope = self._seq_parallel_pre_process(x, rope)
        x = self.transformer_infer.infer(self.transformer_weights, x, rope, modulation, valid_len, skip_layers)
        if self.seq_p_group is not None:
            x = self._seq_parallel_post_process(x)
        return self.post_infer.infer(self.post_weight, x[: len(image)], time)

    def infer(self, inputs):
        image, time, modulation = self.pre_infer.infer(self.pre_weight)
        prediction = self._infer_cond_uncond(image, time, modulation, inputs["positive"])
        if self.config["enable_cfg"]:
            negative = self._infer_cond_uncond(image, time, modulation, inputs["negative"], self.config["uncond_skip_layers"])
            prediction = negative + self.config["sample_guide_scale"] * (prediction - negative)
        self.scheduler.noise_pred = prediction
