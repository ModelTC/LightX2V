import torch

from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.networks.minimax_h3.parallel import gather_packed_sequence, shard_packed_sequence


class MiniMaxH3BaseModel(BaseTransformerModel):
    @torch.no_grad()
    def _infer_cond_uncond(self, inputs, infer_condition=True):
        if not infer_condition:
            raise ValueError("MiniMax-H3 does not execute an unconditional pass")
        prompt_embeds = inputs["text_encoder_output"]["prompt_embeds"]
        pre = self.pre_infer.infer(self.pre_weight, prompt_embeds)
        if self.seq_p_group is not None:
            pre = self._seq_parallel_pre_process(pre)
        hidden_states = self.transformer_infer.infer(self.transformer_weights, pre)
        return self.post_infer.infer(self.post_weight, hidden_states, pre, self._seq_parallel_post_process)

    def _seq_parallel_pre_process(self, pre_infer_out):
        return shard_packed_sequence(pre_infer_out, self.seq_p_group)

    def _seq_parallel_post_process(self, output, pre_infer_out):
        return gather_packed_sequence(output, pre_infer_out, self.seq_p_group)
