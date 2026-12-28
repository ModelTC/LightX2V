# SPDX-License-Identifier: Apache-2.0
"""Structured PreInfer -> TransformerInfer -> PostInfer I/O payloads for MAGI-2."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from lightx2v.models.networks.magi2.packing import SpShardPlan


@dataclass
class Magi2PreInferOut:
    streams: torch.Tensor
    rope: torch.Tensor
    modality_ids: torch.Tensor
    used_tokens: int
    sparse_blocks: torch.Tensor | None = None


@dataclass
class Magi2PreviewPreInferOut:
    streams: torch.Tensor
    rope: torch.Tensor
    modality_ids: torch.Tensor
    used_tokens: int
    plan: SpShardPlan


@dataclass
class Magi2RefinerPreInferOut:
    rows: torch.Tensor
    rope: torch.Tensor
    modality_ids: torch.Tensor
    q_ranges: torch.Tensor
    k_ranges: torch.Tensor
    plan: SpShardPlan
    inverse: torch.Tensor
