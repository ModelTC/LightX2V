import torch
import torch.nn.functional as F

from lightx2v.models.networks.minimax_h3.infer.module_io import MiniMaxH3VelocityOutput
from lightx2v.utils.envs import GET_DTYPE


class MiniMaxH3PostInfer:
    def __init__(self, config):
        self.config = config

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def norm_out(self, weights, hidden_states, pre_infer_out):
        modulation = pre_infer_out.norm_out_modulation
        if modulation is None:
            # ADALN CACHE SYNC: The offline builder persists this exact
            # norm_out.linear result. Mirror changes there and regenerate caches.
            if pre_infer_out.temb is None:
                raise RuntimeError("MiniMax-H3 final-norm modulation is missing")
            modulation = weights.norm_out_linear.apply(F.silu(pre_infer_out.temb).to(GET_DTYPE()))
        shift, scale = modulation.chunk(2, dim=-1)
        indices = pre_infer_out.timestep_indices
        hidden_states = weights.norm_out.apply(hidden_states)
        hidden_states = hidden_states * (1.0 + scale.index_select(0, indices))
        hidden_states = hidden_states + shift.index_select(0, indices)
        return hidden_states.float()

    def infer(self, weights, hidden_states, pre_infer_out, gather_sequence):
        hidden_states = self.norm_out(weights, hidden_states, pre_infer_out)
        video = weights.proj_out.apply(hidden_states)
        audio = weights.audio_proj_out.apply(hidden_states)
        if pre_infer_out.sequence_parallel_state is not None:
            # Gather both FP32 predictions in one collective before selecting global modality rows.
            predictions = gather_sequence(torch.cat((video, audio), dim=-1), pre_infer_out)
            video, audio = predictions.split((video.shape[-1], audio.shape[-1]), dim=-1)
        return MiniMaxH3VelocityOutput(
            video=video.index_select(0, pre_infer_out.video_indices),
            audio=audio.index_select(0, pre_infer_out.audio_indices),
        )
