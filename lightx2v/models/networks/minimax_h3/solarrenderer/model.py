"""Solar adapter loading and assembly of the native H3 inference stages."""

import torch

from ..infer.autoregressive.solarrenderer.pre_infer import SolarPreInfer
from ..infer.autoregressive.solarrenderer.rope import SolarRope  # noqa: F401 - registers upstream-precision RoPE
from ..infer.autoregressive.solarrenderer.transformer_infer import SolarCausalOffloadTransformerInfer, SolarCausalTransformerInfer
from ..model import MiniMaxH3Model
from ..parallel import shard_full_packed_sequence
from .lora import merge_solar_loras


class SolarModel(MiniMaxH3Model):
    def _should_init_empty_model(self):
        # Solar merges its two adapters jointly inside _load_ckpt; the shared
        # deferred single-adapter initialization must not leave operators empty.
        return False

    def _load_ckpt(self, unified_dtype, sensitive_layer):
        if self.config.get("use_adaln_cache", False):
            from .adaln_cache import adapter_identities

            adapter_identities(self.config)
        weights = super()._load_ckpt(unified_dtype, sensitive_layer)
        merge_solar_loras(weights, self.config)
        return weights

    def _init_infer_class(self):
        super()._init_infer_class()
        self.pre_infer_class = SolarPreInfer
        self.transformer_infer_class = SolarCausalOffloadTransformerInfer if self.cpu_offload else SolarCausalTransformerInfer

    def _seq_parallel_pre_process(self, pre):
        return shard_full_packed_sequence(pre, self.seq_p_group)

    @torch.no_grad()
    def infer(self, inputs):
        # The runner owns pre/post residency for the whole request, including
        # clean commits after step 4. Block buffers remain on the shared path.
        output = self._infer_cond_uncond(inputs, infer_condition=True)
        self.scheduler.video_noise_pred, self.scheduler.audio_noise_pred = output.video, output.audio
        if self.scheduler.condition_cache is not None:
            self.scheduler.condition_cache.ready = True
