import torch
import torch.distributed as dist


def tp_all_reduce_sum_(tensor, tp_group, tp_size):
    """Sum a tensor in place across the Intel XPU tensor-parallel group."""
    if tp_size <= 2:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=tp_group)
        return

    # oneCCL all-reduce has hung on eight-device groups. Sum in rank order.
    partials = [torch.empty_like(tensor) for _ in range(tp_size)]
    dist.all_gather(partials, tensor.contiguous(), group=tp_group)
    tensor.copy_(partials[0])
    for partial in partials[1:]:
        tensor.add_(partial)
