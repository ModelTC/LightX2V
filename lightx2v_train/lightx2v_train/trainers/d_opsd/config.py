from dataclasses import dataclass


@dataclass(frozen=True)
class DOPSDConfig:
    rollout_steps: int = 4
    ema_decay: float = 0.9999
    export_student: bool = True

    def __post_init__(self):
        if self.rollout_steps < 1 or not 0 <= self.ema_decay < 1:
            raise ValueError("Expected positive rollout_steps and 0 <= ema_decay < 1.")
