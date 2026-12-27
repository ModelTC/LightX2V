from dataclasses import dataclass

import torch

from lightx2v.models.networks.kandinsky_s2v.infer.utils import FrameAlignedPlan


@dataclass
class KandinskyS2VPreInferOutput:
    """Inputs of the visual blocks. Under sequence parallelism the per-token tensors hold this rank's shard."""

    visual: torch.Tensor
    rope: torch.Tensor
    time_index: torch.Tensor
    text: torch.Tensor
    audio: torch.Tensor
    time_embed: torch.Tensor
    time_embed_full: torch.Tensor
    audio_plan: FrameAlignedPlan
    visual_shape: tuple
    seq_len: int
