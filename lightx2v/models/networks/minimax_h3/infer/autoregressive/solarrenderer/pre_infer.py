"""Solar text refinement cache and causal attention inputs."""

from dataclasses import dataclass

import torch

from ...module_io import MiniMaxH3PreInferOutput
from ...pre_infer import MiniMaxH3PreInfer
from .condition_cache import SolarConditionCache


@dataclass
class SolarPreInferOutput(MiniMaxH3PreInferOutput):
    valid_length: int = 0
    segment_plan: torch.Tensor | None = None
    history_key: torch.Tensor | None = None
    history_value: torch.Tensor | None = None
    write_key: torch.Tensor | None = None
    write_value: torch.Tensor | None = None
    condition_rows: torch.Tensor | None = None
    condition_segments: list | None = None


class SolarPreInfer(MiniMaxH3PreInfer):
    def prepare_inputs(self, weights, prompt_embeds):
        if not self.config.get("use_condition_cache", False):
            return super().prepare_inputs(weights, prompt_embeds)
        from lightx2v.utils.envs import GET_DTYPE

        scheduler = self.scheduler
        layout = scheduler.layout
        if scheduler.projected_text is None:
            projected = weights.context_embedder.apply(prompt_embeds.to(GET_DTYPE()))
            scheduler.projected_text = self._refine_text(weights, projected)
        video = weights.proj_in.apply(scheduler.video_latents.float()).to(GET_DTYPE())
        hidden = video.new_zeros((layout.sequence_length, self.hidden_size))
        hidden.index_copy_(0, layout.video_indices, video)
        hidden.index_copy_(0, layout.audio_indices, self.project_audio(weights))
        hidden.index_copy_(0, layout.text_indices, scheduler.projected_text)
        return hidden, self.prepare_rope()

    def _refine_text(self, weights, text_embeds):
        if not self.config.get("cache_text_refiner", False):
            return super()._refine_text(weights, text_embeds)
        # The prompt is fixed per request; scheduler.clear resets this cache.
        if self.scheduler.refined_text is None:
            self.scheduler.refined_text = super()._refine_text(weights, text_embeds)
        return self.scheduler.refined_text

    def infer(self, weights, prompt_embeds):
        pre = super().infer(weights, prompt_embeds)
        scheduler = self.scheduler
        if not self.config.get("use_condition_cache", False):
            return SolarPreInferOutput(**vars(pre), valid_length=scheduler.layout.sequence_length, segment_plan=scheduler.segment_plan)
        if scheduler.condition_cache is None:
            scheduler.condition_cache = SolarConditionCache()
        rows, segments = scheduler.condition_cache.select(scheduler)
        for name in ("hidden_states", "timestep_indices", "adaln_indices"):
            setattr(pre, name, getattr(pre, name).index_select(0, rows))
        pre.rotary_emb = tuple(tensor.index_select(0, rows) for tensor in pre.rotary_emb)
        target_count = scheduler.target_span[1] - scheduler.target_span[0]
        pre.video_indices = torch.arange(rows.numel() - target_count, rows.numel(), device=rows.device)
        pre.audio_indices = pre.text_indices = rows[:0]
        return SolarPreInferOutput(**vars(pre), valid_length=rows.numel(), condition_rows=rows, condition_segments=segments)
