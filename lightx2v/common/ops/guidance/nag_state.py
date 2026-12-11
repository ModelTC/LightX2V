from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from torch import Tensor

    from .nag_stats import NAGStats


@dataclass(frozen=True)
class NAGConfig:
    scale: float
    tau: float
    alpha: float
    sigma_end: float
    inplace: bool = False

    def active_steps(self, sigmas: Tensor) -> tuple[bool, ...]:
        return tuple((sigmas >= self.sigma_end).tolist())


@dataclass(frozen=True)
class NAGRequest:
    prompt: str
    config: NAGConfig
    stats_path: str | None


@dataclass(frozen=True)
class NAGRuntimeState:
    config: NAGConfig
    context: Tensor
    active_steps: tuple[bool, ...]
    stats: NAGStats | None = None


def resolve_nag_request(input_info, defaults) -> NAGRequest | None:
    """Apply the deployment's guidance settings when this request enables NAG."""
    stats_path = input_info.nag_stats_path
    if not input_info.enable_nag:
        if stats_path is not None:
            raise ValueError("nag_stats_path requires enable_nag")
        return None

    nag = NAGConfig(defaults["nag_scale"], defaults["nag_tau"], defaults["nag_alpha"], defaults["nag_sigma_end"])
    if nag.scale == 1 or nag.alpha == 0:
        if stats_path is not None:
            raise ValueError("nag_stats_path requires nag_scale > 1 and nag_alpha > 0")
        logger.info("NAG with nag_scale=1 or nag_alpha=0 returns the positive branch, so the negative branch is skipped")
        return None
    return NAGRequest(defaults["nag_negative_prompt"].strip(), nag, stats_path)


def log_nag_schedule(config: NAGConfig, sigmas: Tensor, active: tuple[bool, ...]):
    steps = [index for index, enabled in enumerate(active) if enabled]
    values = [round(value, 4) for value in sigmas.tolist()]
    logger.info(f"NAG scale={config.scale}, tau={config.tau}, alpha={config.alpha}, sigma_end={config.sigma_end}: active steps {steps} for sigmas {values}")
