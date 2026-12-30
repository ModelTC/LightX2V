# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 inference and streamed host-weight lifetime on Hygon DCUs."""

import torch
from loguru import logger

from lightx2v.models.networks.magi2.base_model import Magi2BaseModel
from lightx2v_platform.ops.offload.hygon_dcu import HygonHostCache

from .checkpoint import HygonCheckpoint


class PlatformBaseModel(Magi2BaseModel):
    def __init__(self, *args, **kwargs):
        self._expert_cache = None
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            if self._expert_cache is not None:
                self._expert_cache.close()
            raise

        if self._expert_cache is not None:
            dense_bytes = self._expert_cache.dense_bytes
            expert_bytes = self._expert_cache.registered_bytes - dense_bytes
            logger.info(f"[magi2] EP rank {self.shard.ep_rank}: HIP registered {expert_bytes / 2**30:.2f} GiB of streamed experts and {dense_bytes / 2**30:.2f} GiB of dense blocks")

    def _configure_platform_infer(self):
        from .infer import HygonOffloadTransformerInfer, HygonTransformerInfer

        self.transformer_infer_class = HygonOffloadTransformerInfer if self.cpu_offload else HygonTransformerInfer

    def _checkpoint_adapter(self):
        pin_dense = self.config.get("magi2_hygon_pin_dense", False)
        if not self.config.get("magi2_hygon_pin_experts", False):
            if pin_dense:
                raise ValueError("magi2_hygon_pin_dense requires magi2_hygon_pin_experts=true")
            return None
        if self.dit_quantized or self.param_dtype != torch.bfloat16:
            raise ValueError("magi2_hygon_pin_experts requires official BF16 MAGI-2 on Hygon DCU")
        if not self.cpu_offload or self.offload_granularity != "block" or self.pin_cpu_weights or self.config.get("pin_expert_down_blocks", 0):
            raise ValueError("magi2_hygon_pin_experts requires block offload with pin_cpu_weights=false and pin_expert_down_blocks=0")

        arch = self.arch_config
        streamed = len(set(arch.moe_layers) - self.resident_block_indices)
        # W13 and W2 contain three BF16 projections per local expert.
        expert_width = arch.split_merge_dim // arch.moe_num_heads
        rank_bytes = streamed * self.shard.local_num_heads * arch.moe_num_experts * expert_width * arch.moe_expert_intermediate_size * 3 * 2
        self._expert_cache = HygonHostCache(self.device, rank_bytes, reserve_gib=self.config.get("magi2_hygon_pin_reserve_gib"))
        return HygonCheckpoint(self._expert_cache, self.resident_block_indices, pin_dense=pin_dense)

    def close(self):
        try:
            super().close()
        finally:
            if self._expert_cache is not None:
                self._expert_cache.close()
