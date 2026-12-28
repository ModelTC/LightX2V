"""Pipeline parallel runtime state and stage helpers for LightX2V.

Manages patch metadata (how the latent image is split across pipeline patches)
and provides stage-identification utilities (is_pipeline_first_stage, etc.).
"""

from typing import List, Optional

import torch.distributed as dist
from torch.distributed.tensor.device_mesh import init_device_mesh

from lightx2v_platform.base.global_var import AI_DEVICE

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

_pp_group: Optional[dist.ProcessGroup] = None
_runtime_state: Optional["PipelineRuntimeState"] = None


def _validate_pipefusion_config(config):
    """Reject combinations the Flux2 pipeline driver cannot execute."""
    if config["model_cls"] != "flux2" or config.get("model_variant") != "klein":
        raise ValueError("PipeFusion requires Flux2 Klein (model_cls='flux2', model_variant='klein').")
    if config.get("task") not in (None, "t2i"):
        raise ValueError("PipeFusion supports only the 't2i' task.")
    if AI_DEVICE != "cuda":
        raise ValueError(f"PipeFusion requires CUDA, but AI_DEVICE={AI_DEVICE!r}.")
    if config.get("feature_caching", "NoCaching") not in ("NoCaching", "None"):
        raise ValueError(f"PipeFusion cannot be combined with feature_caching={config.get('feature_caching')!r}.")
    if config.get("cpu_offload", False):
        raise ValueError("PipeFusion cannot be combined with cpu_offload.")
    if config.get("unload_modules", False) or config.get("lazy_load", False):
        raise ValueError("PipeFusion does not support unload_modules / lazy_load.")
    if config.get("fls", {}).get("enable", False):
        raise ValueError("PipeFusion cannot be combined with FLS enhancement (fls.enable).")
    if config.get("enable_cfg", False) and config.get("sample_guide_scale", 1.0) > 1.0:
        raise ValueError("PipeFusion does not support CFG; set sample_guide_scale <= 1.0 or enable_cfg=False.")
    if any(config["parallel"].get(key, 1) != 1 for key in ("tensor_p_size", "seq_p_size", "cfg_p_size")):
        raise ValueError("PipeFusion cannot be combined with tensor, sequence or CFG parallelism.")


def init_pipeline_parallel_state(config):
    """Validate Flux2 settings before creating the pipeline process groups."""
    global _pp_group, _runtime_state
    _validate_pipefusion_config(config)
    parallel = config["parallel"]
    state = PipelineRuntimeState(parallel)
    mesh = init_device_mesh(AI_DEVICE, (1, parallel["pp_size"], 1), mesh_dim_names=("cfg_p", "pp", "seq_p"))
    config["device_mesh"] = mesh
    config["tensor_parallel"] = False
    config["seq_parallel"] = False
    config["cfg_parallel"] = False
    config["pipefusion_parallel"] = True
    _pp_group = mesh.get_group(mesh_dim="pp")
    _runtime_state = state


def reset_pipeline_parallel_state():
    """Reset the pipeline-parallel global state.

    Provides an explicit teardown so the same process can rebuild a runner,
    switch parallel configs, or run multiple tests without carrying stale
    group/state (see ``init_pipeline_parallel_state``).
    """
    global _pp_group, _runtime_state
    _pp_group = None
    _runtime_state = None


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------


def get_pp_group() -> dist.ProcessGroup:
    assert _pp_group is not None, "pipeline parallel group is not initialised"
    return _pp_group


def get_pipeline_parallel_rank() -> int:
    return dist.get_rank(get_pp_group())


def get_pipeline_parallel_world_size() -> int:
    return dist.get_world_size(get_pp_group())


def is_pipeline_first_stage() -> bool:
    return get_pipeline_parallel_rank() == 0


def is_pipeline_last_stage() -> bool:
    return get_pipeline_parallel_rank() == get_pipeline_parallel_world_size() - 1


def get_pipeline_runtime_state() -> "PipelineRuntimeState":
    assert _runtime_state is not None, "PipelineRuntimeState not initialised"
    return _runtime_state


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------


class PipelineRuntimeState:
    """Runtime metadata for patch-level pipeline parallelism (PipeFusion).

    Computes how the latent token sequence is split into *patches* so that
    each pipeline stage processes a subset of patches in async mode.
    """

    def __init__(self, parallel):
        self.num_pipeline_patch = parallel.get("num_pipeline_patch", 4)
        self.warmup_steps = parallel.get("pipeline_warmup_steps", 1)
        if self.num_pipeline_patch <= 0:
            raise ValueError(f"num_pipeline_patch must be >= 1, got {self.num_pipeline_patch}.")
        if self.warmup_steps <= 0:
            raise ValueError(f"pipeline_warmup_steps must be >= 1, got {self.warmup_steps}.")

        self.pipeline_patch_idx = 0
        self.patch_mode = False
        self.pp_patches_token_num: List[int] = []
        self.pp_patches_token_start_end_idx_global: List[List[int]] = []

    def set_patch_layout(self, total_tokens: int):
        if self.num_pipeline_patch > total_tokens:
            raise ValueError(f"num_pipeline_patch ({self.num_pipeline_patch}) exceeds token count ({total_tokens}); each patch would be empty.")

        base, remainder = divmod(total_tokens, self.num_pipeline_patch)
        self.pp_patches_token_num = []
        self.pp_patches_token_start_end_idx_global = []
        start = 0
        for i in range(self.num_pipeline_patch):
            n = base + (1 if i < remainder else 0)
            self.pp_patches_token_num.append(n)
            self.pp_patches_token_start_end_idx_global.append([start, start + n])
            start += n

    # -- patch mode ----------------------------------------------------------

    def set_patched_mode(self, patch_mode: bool):
        self.patch_mode = patch_mode
        self.pipeline_patch_idx = 0

    def next_patch(self):
        if self.patch_mode:
            self.pipeline_patch_idx += 1
            if self.pipeline_patch_idx >= self.num_pipeline_patch:
                self.pipeline_patch_idx = 0
