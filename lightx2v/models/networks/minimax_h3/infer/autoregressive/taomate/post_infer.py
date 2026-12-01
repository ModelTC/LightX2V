"""Stage3 projects video velocity; Base10 supplies every audio milestone."""

from lightx2v.models.networks.minimax_h3.infer.module_io import MiniMaxH3VelocityOutput
from lightx2v.models.networks.minimax_h3.infer.post_infer import MiniMaxH3PostInfer


class TaoMateH3PostInfer(MiniMaxH3PostInfer):
    def infer(self, weights, hidden_states, pre_infer_out, gather_sequence):
        hidden_states = self.norm_out(weights, hidden_states, pre_infer_out)
        video = weights.proj_out.apply(hidden_states)
        if pre_infer_out.sequence_parallel_state is not None:
            video = gather_sequence(video, pre_infer_out)
        audio = hidden_states.new_zeros((pre_infer_out.audio_indices.numel(), self.scheduler.audio_latents.shape[-1]))
        return MiniMaxH3VelocityOutput(video=video.index_select(0, pre_infer_out.video_indices), audio=audio)


__all__ = ["TaoMateH3PostInfer"]
