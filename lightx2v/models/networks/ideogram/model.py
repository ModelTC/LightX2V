import torch.distributed as dist
import torch.nn.functional as F

from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.networks.ideogram.infer import IdeogramPostInfer, IdeogramPreInfer, IdeogramTransformerInfer
from lightx2v.models.networks.ideogram.weights import IdeogramPostWeights, IdeogramPreWeights, IdeogramTransformerWeights


class IdeogramModel(BaseTransformerModel):
    pre_weight_class = IdeogramPreWeights
    transformer_weight_class = IdeogramTransformerWeights
    post_weight_class = IdeogramPostWeights

    def __init__(self, model_path, config, device):
        super().__init__(model_path, config, device)
        self._init_infer_class()
        self._init_weights()
        self._init_infer()

    def _init_infer_class(self):
        self.pre_infer_class = IdeogramPreInfer
        self.transformer_infer_class = IdeogramTransformerInfer
        self.post_infer_class = IdeogramPostInfer

    def _init_infer(self):
        self.pre_infer = self.pre_infer_class(self.config)
        self.transformer_infer = self.transformer_infer_class(self.config, self.seq_p_group)
        self.post_infer = self.post_infer_class()
        if self.cpu_offload:
            self.pre_weight.to_cuda()
            self.post_weight.to_cuda()
            self._init_offload_manager()

    def _seq_parallel_pre_process(self, x):
        size = dist.get_world_size(self.seq_p_group)
        rank = dist.get_rank(self.seq_p_group)
        padding = -len(x) % size
        if padding:
            x = F.pad(x, (0, 0, 0, padding))
        return x.chunk(size)[rank]

    def _seq_parallel_post_process(self, x, length):
        output = x.new_empty((len(x) * dist.get_world_size(self.seq_p_group), x.shape[1]))
        dist.all_gather_into_tensor(output, x.contiguous(), group=self.seq_p_group)
        return output[:length]

    def prepare_inputs(self, text, references, output_grid):
        condition, cos, sin = self.pre_infer.prepare(self.pre_weight, text, references, output_grid)
        if self.seq_p_group is not None:
            cos, sin = self._seq_parallel_pre_process(cos), self._seq_parallel_pre_process(sin)
        return condition, cos, sin

    def _infer_cond_uncond(self, inputs):
        condition, cos, sin = inputs
        x, modulation = self.pre_infer.infer(self.pre_weight, condition)
        length = len(x)
        if self.seq_p_group is not None:
            x = self._seq_parallel_pre_process(x)
        x = self.transformer_infer.infer(self.transformer_weights.blocks, x, modulation, cos, sin, length)
        if self.seq_p_group is not None:
            x = self._seq_parallel_post_process(x, length)
        return self.post_infer.infer(self.post_weight, x, modulation)

    def infer(self, inputs):
        self.scheduler.noise_pred = self._infer_cond_uncond(inputs)
