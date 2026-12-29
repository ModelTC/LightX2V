from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from torch import Tensor, nn

from .base import ModelCapability


class OPSDCapability(ModelCapability):
    """Model operations for on-policy self-distillation, independent of the training loop."""

    @abstractmethod
    def encode_conditions(self, batch: Mapping[str, Any]) -> tuple[Any, Any]:
        """Return student and teacher conditioning, in that order."""

    @abstractmethod
    def prepare_latents(self, batch: Mapping[str, Any]) -> Tensor:
        """Sample the initial noisy state in the denoiser's layout and dtype."""

    @abstractmethod
    def build_schedule(self, latents: Tensor, num_steps: int) -> Sequence[tuple[Tensor, Tensor]]:
        """Return pairs of current and next model times, each of shape [B]."""

    @abstractmethod
    def predict_velocity(self, latents: Tensor, t: Tensor, condition: Any, role: Literal["student", "teacher", "base"]) -> Tensor:
        """Match the latent layout and time direction of step(). Base disables adapters for validation."""

    @abstractmethod
    def step(self, latents: Tensor, velocity: Tensor, t: Tensor, next_t: Tensor) -> Tensor:
        """Advance one transition using the model's time and velocity convention."""

    @abstractmethod
    def adapter_pairs(self) -> dict[str, tuple[nn.Parameter, nn.Parameter]]:
        """Map names to (student, frozen teacher) parameters in student optimizer order."""
