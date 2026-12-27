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
    def prepare_text(self, weights, prompt_embeds):
        if not (self.config.get("cache_text_refiner", False) or self.config.get("use_condition_cache", False)):
            return super().prepare_text(weights, prompt_embeds)
        if self.scheduler.refined_text is None:
            self.scheduler.refined_text = super().prepare_text(weights, prompt_embeds)
        return self.scheduler.refined_text

    def prepare_rope(self):
        if self.scheduler.chunk_rope is None:
            self.scheduler.chunk_rope = super().prepare_rope()
        return self.scheduler.chunk_rope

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
