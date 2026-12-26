"""Direct and staged QKV layout shared by Ulysses IPC producers."""

import triton
import triton.language as tl

from .ulysses_layout import load_qkv_tile


@triton.jit
def qkv_store_ptr(staging, peer_ptrs, rank, token, head, d, rows, HEADS: tl.constexpr, DIM: tl.constexpr, GROUPS: tl.constexpr, GROUP_HEADS: tl.constexpr):
    # The local heads and all first-group heads go straight to their attention input slots.
    world: tl.constexpr = HEADS // (GROUPS * GROUP_HEADS)
    block = head // GROUP_HEADS
    peer = block // GROUPS
    group = block % GROUPS
    remote = tl.load(peer_ptrs.to(tl.pointer_type(tl.uint64)) + peer, head < HEADS, 0)
    direct = (peer == rank) | (group == 0)
    base = tl.where(direct, remote, staging.to(tl.uint64))
    # Staging follows the cyclic peer order and skips group zero.
    peer_slot = (peer + world - rank - 1) % world
    slot = tl.where(direct, group * world + rank, peer_slot * (GROUPS - 1) + group - 1)
    row = slot[:, None].to(tl.int64) * rows + token
    offset_out = (row * 3 * GROUP_HEADS + head[:, None] % GROUP_HEADS) * DIM + d[None, :]
    return base[:, None].to(tl.pointer_type(staging.dtype.element_ty)) + offset_out


@triton.jit
def store_qk_with_v(dst, qk_id, qk, v_ptr, mask, GROUP_HEADS: tl.constexpr, DIM: tl.constexpr):
    group_width: tl.constexpr = GROUP_HEADS * DIM
    # Q and K run in separate programs. Only the Q program copies V.
    if qk_id == 0:
        tl.store(dst + 2 * group_width, tl.load(v_ptr, mask, 0), mask)
    tl.store(dst + qk_id * group_width, qk, mask)


@triton.jit
def _pack_qkv(
    q,
    k,
    v,
    staging,
    peer_ptrs,
    rank,
    rows,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, BLOCK_D)
    mask = (head[:, None] < HEADS) & (d[None, :] < DIM)
    dst = qkv_store_ptr(staging, peer_ptrs, rank, token, head, d, rows, HEADS, DIM, GROUPS, GROUP_HEADS)
    group_width: tl.constexpr = GROUP_HEADS * DIM
    tl.store(dst, load_qkv_tile(q, token, head[:, None], d[None, :], mask, Q_STRIDE), mask)
    tl.store(dst + group_width, load_qkv_tile(k, token, head[:, None], d[None, :], mask, K_STRIDE), mask)
    tl.store(dst + 2 * group_width, load_qkv_tile(v, token, head[:, None], d[None, :], mask, V_STRIDE), mask)


def pack_qkv(q, k, v, staging, peer_ptrs, rank, groups):
    rows, heads, dim = q.shape
    block_heads = 16
    grid = (rows, triton.cdiv(heads, block_heads))
    _pack_qkv[grid](
        q,
        k,
        v,
        staging,
        peer_ptrs,
        rank,
        rows,
        q.stride(),
        k.stride(),
        v.stride(),
        heads,
        dim,
        groups,
        staging.shape[-2],
        block_heads,
        triton.next_power_of_2(dim),
    )


@triton.jit
def return_heads(x, peer_ptrs, rank, group, rows, WORLD: tl.constexpr, GROUPS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    peer = pid % WORLD
    offset = (pid // WORLD).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    count = tl.cast(rows, tl.int64) * WIDTH
    mask = offset < count
    base = tl.load(peer_ptrs.to(tl.pointer_type(tl.uint64)) + peer).to(tl.pointer_type(x.dtype.element_ty))
    data = tl.load(x + peer * count + offset, mask, 0)

    # Each destination gets its rows in projection order [row, source, group, channel].
    output = base + 3 * WORLD * GROUPS * count
    output_width: tl.constexpr = WORLD * GROUPS * WIDTH
    row = offset // WIDTH
    column = (rank * GROUPS + group) * WIDTH + offset % WIDTH
    tl.store(output + row * output_width + column, data, mask)
