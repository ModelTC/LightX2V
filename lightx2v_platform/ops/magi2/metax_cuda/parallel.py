# SPDX-License-Identifier: Apache-2.0
"""Two-stage expert parallel communication on the MAGI-2 attention mesh."""

from __future__ import annotations

import torch
import torch.distributed as dist


def ep_mesh_groups(mesh, ep_group):
    if mesh is None or ep_group is None or mesh.mesh_dim_names != ("kv", "ulysses"):
        raise ValueError("Two-stage EP needs a paired KV attention mesh")
    if mesh.mesh.flatten().tolist() != dist.get_process_group_ranks(ep_group):
        raise ValueError("EP ranks must match the row-major attention mesh order")
    return mesh.get_group("ulysses"), mesh.get_group("kv")


def start_mesh_exchange(send, row, col, *, target=None):
    """Start a BF16 exchange and return a waiter compatible with Ulysses start_exchange."""
    # C500 EP16 reuses the attention mesh with one 8-rank Ulysses row per NUMA domain.
    # To limit contention on lower-bandwidth cross-NUMA links, group tokens by destination
    # column locally, then exchange with the matching KV peer in the other domain.
    # This reduces cross-NUMA peers per rank from eight to one while preserving
    # expert ownership and the total cross-NUMA payload for both dispatch and return.
    rows, cols = dist.get_world_size(col), dist.get_world_size(row)
    # Each call owns its buffers. The input is [destination rank, tokens, heads, dim], possibly transposed.
    tmp = torch.empty(send.shape, dtype=send.dtype, device=send.device)
    received = torch.empty_like(tmp)
    tmp.view(cols, rows, -1).copy_(send.contiguous().view(rows, cols, -1).transpose(0, 1))
    dist.all_to_all_single(received, tmp, group=row)
    tmp.view(rows, cols, -1).copy_(received.view(cols, rows, -1).transpose(0, 1))
    work = dist.all_to_all_single(received, tmp, group=col, async_op=True)

    def finish():
        # Retain the send scratch until the final exchange has been joined.
        nonlocal tmp, received
        work.wait()
        result = received if target is None else target.copy_(received)
        del tmp, received
        return result

    return finish
