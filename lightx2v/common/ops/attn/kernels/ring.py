import torch
import triton
import triton.language as tl


@triton.jit
def _merge_attention_blocks_kernel(
    out,
    lse,
    block_out,
    block_lse,
    total_rows,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    out_stride_s,
    out_stride_h,
    out_stride_d,
    lse_stride_s,
    lse_stride_h,
    block_out_stride_s,
    block_out_stride_h,
    block_out_stride_d,
    block_lse_stride_s,
    block_lse_stride_h,
    block_d: tl.constexpr,
):
    row = tl.program_id(0)
    row_mask = row < total_rows
    sequence = row // heads
    head = row % heads
    offsets = tl.arange(0, block_d)
    value_mask = row_mask & (offsets < head_dim)

    lse_offset = sequence * lse_stride_s + head * lse_stride_h
    block_lse_offset = sequence * block_lse_stride_s + head * block_lse_stride_h
    old_lse = tl.load(lse + lse_offset, mask=row_mask).to(tl.float32)
    current_lse = tl.load(block_lse + block_lse_offset, mask=row_mask).to(tl.float32)
    maximum_lse = tl.maximum(old_lse, current_lse)
    old_scale = tl.exp(old_lse - maximum_lse)
    current_scale = tl.exp(current_lse - maximum_lse)
    scale_sum = old_scale + current_scale
    new_lse = maximum_lse + tl.log(scale_sum)

    out_offsets = sequence * out_stride_s + head * out_stride_h + offsets * out_stride_d
    block_out_offsets = sequence * block_out_stride_s + head * block_out_stride_h + offsets * block_out_stride_d
    old_out = tl.load(out + out_offsets, mask=value_mask).to(tl.float32)
    current_out = tl.load(block_out + block_out_offsets, mask=value_mask).to(tl.float32)
    merged_out = (old_scale * old_out + current_scale * current_out) / scale_sum

    tl.store(out + out_offsets, merged_out, mask=value_mask)
    tl.store(lse + lse_offset, new_lse, mask=row_mask)


def merge_attention_blocks(out, lse, block_out, block_lse):
    if not all(tensor.is_cuda and tensor.device == out.device for tensor in (lse, block_out, block_lse)):
        return None
    if out.ndim != 3 or block_out.shape != out.shape:
        return None
    sequence, heads, head_dim = out.shape
    if lse.shape != (sequence, heads) or block_lse.shape != lse.shape:
        return None
    if out.dtype != torch.float32 or lse.dtype != torch.float32 or block_lse.dtype != torch.float32:
        return None
    if head_dim <= 0 or head_dim > 256:
        return None

    try:
        block_d = triton.next_power_of_2(head_dim)
        with torch.cuda.device(out.device):
            _merge_attention_blocks_kernel[(sequence * heads,)](
                out,
                lse,
                block_out,
                block_lse,
                sequence * heads,
                heads,
                head_dim,
                *out.stride(),
                *lse.stride(),
                *block_out.stride(),
                *block_lse.stride(),
                block_d,
                num_warps=2 if block_d <= 128 else 4,
            )
    except (RuntimeError, ValueError):
        return None
    return out, lse
