"""Initialize device communication and parallel execution."""

import os
from contextlib import contextmanager

from loguru import logger


def is_main_process() -> bool:
    """Use global rank zero, including single-process inference."""
    import torch.distributed as dist

    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def get_rank_and_world_size() -> tuple[int, int]:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


@contextmanager
def sync_rank_errors(stage: str):
    """Propagate local failures before the next collective.

    All ranks in the default process group must enter these stages in the same order.
    """
    rank, world_size = get_rank_and_world_size()
    if world_size == 1:
        yield
        return

    import torch
    import torch.distributed as dist

    device = "cpu"
    if dist.get_backend() != "gloo":
        from lightx2v_platform.base.global_var import AI_DEVICE

        device = AI_DEVICE

    error = None
    try:
        yield
    except BaseException as exc:
        error = exc

    # The success path only reduces one integer. Broadcast details on failure.
    failed_rank = torch.full((), rank if error is not None else world_size, dtype=torch.int32, device=device)
    dist.all_reduce(failed_rank, op=dist.ReduceOp.MIN)
    source = failed_rank.item()
    if source == world_size:
        return

    detail = [f"{type(error).__name__}: {error}" if rank == source else None]
    dist.broadcast_object_list(detail, src=source)
    if error is not None:
        raise error
    raise RuntimeError(f"{stage} failed on rank {source}: {detail[0]}")


def configure_nccl_graph(config):
    """Configure Ulysses graph communication before creating process groups."""
    import torch

    from lightx2v_platform.base.global_var import AI_DEVICE

    parallel = config.get("parallel") or {}
    if AI_DEVICE != "cuda" or not config.get("use_cuda_graph", False) or parallel.get("seq_p_size", 1) <= 1 or parallel.get("seq_p_attn_type", "ulysses") != "ulysses":
        return

    # Older NCCL reuses incomplete IPC mappings for cuMem-backed buffer views.
    # https://github.com/pytorch/torchtitan/pull/5393
    # https://github.com/NVIDIA/nccl/pull/2362
    nccl_version = torch.cuda.nccl.version()
    if nccl_version < (2, 32, 3) and os.environ.get("NCCL_GRAPH_REGISTER") != "0":
        logger.warning(
            f"NCCL {'.'.join(map(str, nccl_version))} has an IPC registration bug with Ulysses CUDA Graphs; "
            "setting NCCL_GRAPH_REGISTER=0. Graph and compile remain enabled. NCCL 2.32.3 fixes this issue."
        )
        os.environ["NCCL_GRAPH_REGISTER"] = "0"


def init_parallel(config):
    """Create the model's parallel mesh and warm up its communication."""
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor.device_mesh import init_device_mesh

    from lightx2v_platform.base.global_var import AI_DEVICE

    parallel = config.get("parallel", False)
    if not parallel or config.get("model_cls") == "swiftvr":
        # SwiftVR owns its chunk group and validates its parallel settings in the runner.
        return

    tensor_p_size = parallel.get("tensor_p_size", 1)
    cfg_p_size = parallel.get("cfg_p_size", 1)
    seq_p_size = parallel.get("seq_p_size", 1)
    pp_size = parallel.get("pp_size", 1)
    if cfg_p_size > 1 and not config.get("enable_cfg", False):
        raise ValueError("parallel.cfg_p_size > 1 requires enable_cfg=true")
    world_size = dist.get_world_size()
    expected_world_size = tensor_p_size * cfg_p_size * seq_p_size * pp_size
    if expected_world_size != world_size:
        raise ValueError(
            f"Parallel sizes must match the distributed world size: tensor_p_size ({tensor_p_size}) * cfg_p_size ({cfg_p_size}) * seq_p_size ({seq_p_size}) * pp_size ({pp_size}) != world_size ({world_size})."
        )

    if config.get("model_cls") == "hunyuan_image3" and parallel.get("phase_aware", False):
        from lightx2v.models.networks.hunyuan_image3.parallel import initialize_hunyuan_image3_parallel_runtime

        initialize_hunyuan_image3_parallel_runtime(config)
        config["pipefusion_parallel"] = False
    elif pp_size > 1:
        from lightx2v.models.networks.flux2.infer.pipefusion import init_pipeline_parallel_state

        init_pipeline_parallel_state(config)
    else:
        # Keep the original CFG/SP dimensions without TP. With TP, omit unit
        # dimensions and place TP last so its ranks form contiguous groups.
        mesh_dims = [("cfg_p", cfg_p_size), ("seq_p", seq_p_size)]
        if tensor_p_size > 1:
            mesh_dims = [(name, size) for name, size in mesh_dims if size > 1]
            mesh_dims.append(("tensor_p", tensor_p_size))
        config["device_mesh"] = init_device_mesh(
            AI_DEVICE,
            tuple(size for _, size in mesh_dims),
            mesh_dim_names=tuple(name for name, _ in mesh_dims),
        )
        config["tensor_parallel"] = tensor_p_size > 1
        config["seq_parallel"] = seq_p_size > 1
        config["cfg_parallel"] = cfg_p_size > 1
        config["pipefusion_parallel"] = False

    warmup_device = f"cuda:{torch.cuda.current_device()}" if AI_DEVICE == "cuda" else AI_DEVICE
    warmup_tensor = torch.zeros([1], device=warmup_device)
    dist.all_reduce(warmup_tensor)
