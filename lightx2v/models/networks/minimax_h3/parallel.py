"""Weight and packed-sequence partitioning shared by H3 DiTs."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from lightx2v.models.networks.minimax_h3.infer.module_io import MiniMaxH3SequenceParallelState


def tensor_parallel_split_type(key, *, text_refiner_tensor_parallel=True):
    if key.startswith("token_refiner.") and not text_refiner_tensor_parallel:
        return None
    if any(part in key for part in (".attn.to_q.", ".attn.to_k.", ".attn.to_v.")):
        return "col"
    if ".attn.to_out.0." in key or ".ff.net.2." in key:
        return "row"
    if ".ff.net.0.proj." in key:
        return "ff_fused_col"
    if ".adaln_proj.linear." in key:
        return "col"
    return None


def split_tensor_parallel_weight(key, tensor, tp_size, tp_rank, *, text_refiner_tensor_parallel=True):
    if tp_size == 1:
        return tensor
    split_type = tensor_parallel_split_type(key, text_refiner_tensor_parallel=text_refiner_tensor_parallel)
    if split_type is None or tensor.ndim == 0:
        return tensor
    if split_type == "row":
        # Add row biases after reduction; per-output-channel scales are shared.
        if tensor.ndim < 2 or key.endswith(".weight_scale"):
            return tensor
        if tensor.shape[1] % tp_size:
            raise ValueError(f"Cannot row-shard {key} shape {tuple(tensor.shape)} across TP size {tp_size}")
        return torch.chunk(tensor, tp_size, dim=1)[tp_rank].contiguous()
    if split_type == "ff_fused_col":
        if tensor.shape[0] % 2:
            raise ValueError(f"Invalid H3 fused SwiGLU tensor {key} with shape {tuple(tensor.shape)}")
        half = tensor.shape[0] // 2
        if half % tp_size:
            raise ValueError(f"Cannot fused-column-shard {key} shape {tuple(tensor.shape)} across TP size {tp_size}")
        value, gate = tensor.split(half, dim=0)
        return torch.cat((value.chunk(tp_size, dim=0)[tp_rank], gate.chunk(tp_size, dim=0)[tp_rank]), dim=0).contiguous()
    if tensor.shape[0] % tp_size:
        raise ValueError(f"Cannot column-shard {key} shape {tuple(tensor.shape)} across TP size {tp_size}")
    return torch.chunk(tensor, tp_size, dim=0)[tp_rank].contiguous()


def packed_row_slice(total_length, group):
    world_size, rank = dist.get_world_size(group), dist.get_rank(group)
    length = (total_length + world_size - 1) // world_size
    return slice(rank * length, (rank + 1) * length)


def shard_packed_sequence(pre, group):
    """Split consecutive packed rows evenly, padding only the transport tail."""
    # AV projects only the local rows. Other H3 models still supply the full hidden tensor.
    total_length = pre.timestep_indices.shape[0]
    if total_length == 0:
        raise ValueError("MiniMax-H3 cannot shard an empty packed sequence")
    row_slice = packed_row_slice(total_length, group)
    shard_length = row_slice.stop - row_slice.start
    local_timesteps = pre.timestep_indices[row_slice]
    valid_length = local_timesteps.shape[0]
    padding = shard_length - valid_length

    if pre.hidden_states.shape[0] == total_length:
        # A view would keep all packed rows alive through every block.
        hidden = pre.hidden_states[row_slice]
        pre.hidden_states = F.pad(hidden, (0, 0, 0, padding)) if padding else hidden.clone()
    elif pre.hidden_states.shape[0] != shard_length:
        raise ValueError("Expected either the full packed sequence or the local input shard")

    def pad_rows(rows):
        return F.pad(rows, (0, 0) * (rows.ndim - 1) + (0, padding)) if padding else rows

    pre.sequence_parallel_state = MiniMaxH3SequenceParallelState(
        valid_seq_len=total_length,
        local_valid_len=valid_length,
        timestep_indices=pre.timestep_indices,
        adaln_indices=pre.adaln_indices,
        rotary_emb=pre.rotary_emb,
    )
    pre.timestep_indices = pad_rows(local_timesteps)
    pre.adaln_indices = pad_rows(pre.adaln_indices[row_slice])
    pre.rotary_emb = tuple(pad_rows(tensor[row_slice]) for tensor in pre.rotary_emb)
    return pre


def gather_packed_sequence(output, pre, group):
    state = pre.sequence_parallel_state
    if state is None:
        raise RuntimeError("MiniMax-H3 sequence-parallel metadata is missing")
    shard_length = pre.hidden_states.shape[0]
    if output.shape[0] != shard_length:
        raise RuntimeError(f"MiniMax-H3 local sequence length changed from {shard_length} to {output.shape[0]}")
    gathered = output.new_empty((shard_length * dist.get_world_size(group), *output.shape[1:]))
    dist.all_gather_into_tensor(gathered, output.contiguous(), group=group)
    pre.timestep_indices = state.timestep_indices
    pre.adaln_indices = state.adaln_indices
    pre.rotary_emb = state.rotary_emb
    pre.sequence_parallel_state = None
    return gathered[: state.valid_seq_len]
