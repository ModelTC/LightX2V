"""Device setup and allocator metrics for resident audio inference."""

import torch

from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v_platform.base.global_var import AI_DEVICE


class AudioRunner(DefaultRunner):
    def set_init_device(self):
        if AI_DEVICE == "mps":
            if self.config["cpu_offload"] or self.config["use_compile"]:
                raise ValueError("MPS audio inference requires resident weights and eager execution")
            self.init_device = torch.device("mps")
        elif AI_DEVICE == "cuda":
            self.init_device = torch.device("cuda", torch.cuda.current_device())
        else:
            raise ValueError(f"Audio inference requires CUDA or MPS, got {AI_DEVICE}")

    def synchronize(self):
        if self.init_device.type == "mps":
            torch.mps.synchronize()
        else:
            torch.cuda.synchronize(self.init_device)

    def reset_memory_peak(self):
        if self.init_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.init_device)

    def allocation_metrics(self):
        if self.init_device.type == "mps":
            return {"current_allocated_bytes": torch.mps.current_allocated_memory()}
        return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(self.init_device)}
