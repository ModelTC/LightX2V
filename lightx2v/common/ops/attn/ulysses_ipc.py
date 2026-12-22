"""Single-node Ulysses pipeline with direct peer stores and staged head groups."""

import socket
from weakref import WeakValueDictionary

import torch
import torch.distributed as dist
import triton
from loguru import logger

from .kernels.ulysses_ipc import pack_qkv, return_heads


class UlyssesIPC:
    """Share a workspace across ordered calls on the same sequence group and device."""

    # Layers own the buffers. Unloading the model releases the last reference.
    _workspaces = WeakValueDictionary()

    @classmethod
    def shared(cls, group, q, k, group_size, aux_k, quant_scheme):
        if not q.is_cuda:
            raise ValueError("cuda_ipc requires CUDA tensors")
        if q.shape[1] != k.shape[1]:
            raise ValueError("cuda_ipc does not support GQA")
        if aux_k is not None:
            raise ValueError("cuda_ipc does not support auxiliary tokens")
        if quant_scheme is not None:
            raise ValueError(f"cuda_ipc does not support communication quantization ({quant_scheme})")
        # True and 1.0 would otherwise match a cached integer key of 1.
        if group_size is not None and type(group_size) is not int:
            raise ValueError("IPC group size must be an integer")

        if group is None:
            group = dist.group.WORLD
        key = (group, q.device, q.dtype, *q.shape[1:], group_size)
        workspace = cls._workspaces.get(key)
        if workspace is None:
            workspace = cls._workspaces[key] = cls(*key)
        return workspace

    def __init__(self, group, device, dtype, heads, dim, group_size):
        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.local_heads = heads // self.world
        self.dim = dim
        if group_size is not None and (group_size < 1 or self.local_heads % group_size):
            raise ValueError("IPC group size must be a positive divisor of the local head count")
        self.requested_group_heads = group_size
        self.rows = None
        self.memory = None
        self.main_stream = torch.cuda.current_stream(device)
        self.dtype = dtype
        self.peers = [(self.rank + i) % self.world for i in range(1, self.world)]
        self.streams = []

    def _groups(self, rows):
        if self.requested_group_heads is not None:
            return self.local_heads // self.requested_group_heads
        # SGLang's dense attention heuristic keeps two waves of 128-row tiles per group.
        tiles = triton.cdiv(rows * self.world, 128)
        target = 2 * torch.cuda.get_device_properties(self.main_stream.device).multi_processor_count
        for count in (7, 5, 4, 3, 2):
            if self.local_heads % count == 0 and self.local_heads // count * tiles >= target:
                return count
        # Short sequences still use IPC, with all local heads in one group.
        return 1

    def _allocate_storage(self, numel, devices):
        from torch.distributed._symmetric_memory import empty, rendezvous

        device = self.main_stream.device
        visible = torch.cuda.device_count()
        peer_access = all(devices[p] < visible and torch.cuda.can_device_access_peer(device, devices[p]) for p in self.peers)
        ready = torch.tensor([peer_access, True], dtype=torch.int32, device=device)
        if peer_access:
            try:
                storage = empty(numel, dtype=self.dtype, device=device)
            except torch.OutOfMemoryError:
                ready[1].zero_()
        # No rank may enter rendezvous until all peers have allocated their buffers.
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=self.group)
        all_peers_accessible, allocated = ready.tolist()
        if not all_peers_accessible:
            raise RuntimeError("Ulysses CUDA IPC requires peer access between all GPUs in the sequence group")
        if not allocated:
            raise torch.OutOfMemoryError("Ulysses CUDA IPC workspace allocation failed on at least one rank")
        self.memory = rendezvous(storage, self.group)
        self.storage = storage

    def _prepare_workspace(self, rows):
        device = self.main_stream.device
        groups = self._groups(rows)
        output_width = self.world * self.local_heads * self.dim
        output_numel = rows * output_width
        # Q, K, V and output share one allocation. Resizing is a collective decision.
        capacity = 4 * output_numel
        grow = self.memory is None or self.storage.numel() < capacity
        layout = (rows, self.local_heads, self.dim, self.dtype)
        members = [None] * self.world
        dist.all_gather_object(members, (socket.gethostname(), device.index, groups, layout, grow), group=self.group)
        hosts, devices, group_counts, layouts, needs_growth = zip(*members)
        if len(set(layouts)) != 1:
            raise ValueError("Ulysses CUDA IPC requires matching row counts, heads, dimensions and dtypes across ranks")
        if len(set(hosts)) != 1:
            raise RuntimeError("Ulysses CUDA IPC requires all ranks on the same host")
        if len(set(group_counts)) != 1:
            raise ValueError(f"Ulysses CUDA IPC requires the same group count on all ranks, got {group_counts}")
        if any(needs_growth):
            self._allocate_storage(capacity, devices)

        self.group_heads = self.local_heads // groups
        while len(self.streams) < groups:
            self.streams.append(torch.cuda.Stream(device=device))
        input_shape = (groups, self.world, rows, 3, self.group_heads, self.dim)
        self.inputs = [self.memory.get_buffer(p, input_shape, self.dtype) for p in range(self.world)]
        self.output = self.memory.get_buffer(self.rank, (rows, output_width), self.dtype, 3 * output_numel)
        self.groups = groups
        self.rows = rows
        if self.rank == 0:
            logger.info("Ulysses CUDA IPC: groups={}, heads per group={}, rows per rank={}", groups, self.group_heads, rows)

    def staging_buffer(self, q):
        return q.new_empty((self.world - 1, self.groups - 1, self.rows, 3, self.group_heads, self.dim))

    def apply(self, q, k, v, attend, qkv_transform, allow_strided):
        # A local stream switch must not make just one rank re-enter workspace setup.
        main_stream = torch.cuda.current_stream(q.device)
        if main_stream != self.main_stream:
            main_stream.wait_stream(self.main_stream)
            self.main_stream = main_stream
        if self.rows != q.shape[0]:
            self._prepare_workspace(q.shape[0])
        rank = self.rank
        if qkv_transform is None:
            packed = self.staging_buffer(q)
            pack_qkv(q, k, v, packed, self.memory.buffer_ptrs_dev, rank, self.groups)
        else:
            packed = qkv_transform(q, k, v, self)

        incoming = self.inputs[rank]
        streams = self.streams[: self.groups]
        width = self.group_heads * self.dim
        block = 1024
        grid = (self.world * triton.cdiv(self.rows * width, block),)
        for g, stream in enumerate(streams):
            # One contiguous peer copy per destination. Attention reads the three
            # views while the main stream delivers the following group.
            if g:
                for slot, peer in enumerate(self.peers):
                    self.inputs[peer][g, rank].copy_(packed[slot, g - 1])
            self.memory.barrier(timeout_ms=10000)
            stream.wait_stream(main_stream)
            with torch.cuda.stream(stream):
                group_q, group_k, group_v = incoming[g].flatten(0, 1).unbind(1)
                if not allow_strided:
                    group_q, group_k, group_v = group_q.contiguous(), group_k.contiguous(), group_v.contiguous()
                out = attend(group_q, group_k, group_v).contiguous()
                if out.dtype != self.dtype or out.shape[1] != width:
                    raise ValueError("IPC attention must preserve the input dtype and head width")
                return_heads[grid](out, self.memory.buffer_ptrs_dev, rank, g, self.rows, self.world, self.groups, width, block)

        for stream in streams:
            main_stream.wait_stream(stream)
        # Every peer has read its inputs and written its output slices. The next
        # input barrier protects the local output read from next layer's writers.
        self.memory.barrier(timeout_ms=10000)
        return self.output
