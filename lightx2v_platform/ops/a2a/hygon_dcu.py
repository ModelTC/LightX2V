# SPDX-License-Identifier: Apache-2.0
"""Two-host, equal-split collectives for MAGI-2 on BW1000."""

import torch
import torch.distributed as dist


class HygonMagi2Exchange:
    """Send half a buffer over each inter-host link, then distribute it locally.

    Global ranks 0-7 and 8-15 must be the two hosts in local device order.
    All ranks create groups in the same order, after device selection. The
    subgroups share the default group's lifetime and communication backend.
    """

    def __init__(self, group: dist.ProcessGroup, mode: str):
        if mode not in ("split", "packed", "hybrid", "kv"):
            raise ValueError(f"Unknown MAGI-2 hierarchical exchange mode: {mode!r}")
        if dist.get_world_size() != 16 or dist.get_process_group_ranks(group) != list(range(16)):
            raise ValueError("MAGI-2 hierarchical exchange requires a full 2 x 8 SP/EP group in global rank order")
        self.mode = mode
        rank = dist.get_rank()
        self.host = rank // 8
        for lane in range(8):
            peer = dist.new_group([lane, lane + 8])
            if rank % 8 == lane:
                self.peer = peer
        for base in (0, 8):
            node = dist.new_group(list(range(base, base + 8)))
            if base <= rank < base + 8:
                self.node = node

        # Establish both communicators before registering hundreds of GiB of host pages.
        # A rank-coded token also checks the global source order on the actual fabric.
        device = torch.cuda.current_device() if dist.get_backend(group) == "nccl" else "cpu"
        ids = torch.arange(16, dtype=torch.int32, device=device)
        if not torch.equal(self.start(ids + rank * 16)(), ids * 16 + rank):
            raise RuntimeError("MAGI-2 hierarchical All-to-All failed its rank-order check")

    def gather_kv(self, k: torch.Tensor, v: torch.Tensor):
        """Gather one lane's K/V in global token order, including any host-1 padding."""
        local = torch.stack((k, v), dim=1)
        full = local.new_empty((2 * local.size(0), *local.shape[1:]))
        dist.all_gather_into_tensor(full, local, group=self.peer)
        return full[:, 0].contiguous(), full[:, 1].contiguous()

    def start(self, send: torch.Tensor, *, target: torch.Tensor | None = None):
        """Start inter-host transfer. Finish in launch order, optionally to a strided EP slice."""
        if send.ndim == 0 or send.size(0) != 16 or not send.numel():
            raise ValueError("Expected one nonempty send slice per rank")
        if target is not None and (target.shape != send.shape or target.dtype != send.dtype or target.device != send.device):
            raise ValueError("Expected matching MAGI-2 send and receive buffers")

        # Each pending EP chunk needs its own scratch until wait() consumes it.
        # [destination host, destination lane, ...] -> [source host, destination lane, ...]
        src = send.contiguous().view(2, 8, -1)
        tmp = torch.empty_like(src)
        work = dist.all_to_all_single(tmp, src, group=self.peer, async_op=True)
        packed = self.mode == "packed" or (self.mode in ("hybrid", "kv") and send.nbytes < 16 * 2**20)
        shape = send.shape

        def wait():
            nonlocal tmp, work
            work.wait()
            result = torch.empty_like(tmp)
            if packed:
                # Interleave both hosts to halve the number of local collectives.
                buf = result.view(8, 2, -1)
                buf.copy_(tmp.transpose(0, 1))
                received = tmp.view_as(buf)
                dist.all_to_all_single(received, buf, group=self.node)
                result.copy_(received.transpose(0, 1))
            else:
                # Avoid transposition for large messages.
                for host in range(2):
                    dist.all_to_all_single(result[host], tmp[host], group=self.node)
            del tmp, work
            out = result.view(shape)
            return out if target is None else target.copy_(out)

        return wait
