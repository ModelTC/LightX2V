# SPDX-License-Identifier: Apache-2.0
"""Bind the Ascend checkpoint adapter and transformer at model construction."""

from lightx2v.models.networks.magi2.base_model import Magi2BaseModel

from ._stage_timer import ENABLED, flush_stage_timers
from .checkpoint import AscendCheckpoint
from .infer import AscendOffloadTransformerInfer, AscendPreInfer, AscendTransformerInfer
from .runner import configure


class PlatformBaseModel(Magi2BaseModel):
    def _configure_platform_infer(self):
        # Direct model construction can bypass the deployment runner.
        configure(self.config)
        self.pre_infer_class = AscendPreInfer
        self.transformer_infer_class = AscendOffloadTransformerInfer if self.cpu_offload else AscendTransformerInfer

    def _checkpoint_adapter(self):
        return AscendCheckpoint(self.config, self.arch_config, self.shard)

    if ENABLED:

        def _run_with_residency(self, fn):
            try:
                return super()._run_with_residency(fn)
            finally:
                flush_stage_timers()
