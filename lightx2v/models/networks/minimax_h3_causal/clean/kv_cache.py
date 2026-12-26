"""Pre-RoPE KV for fixed conditions and committed clean AV chunks."""

import torch

from lightx2v.common.ops.attn.sage_attn import SageAttn2Weight, SageTransposedV
from lightx2v.common.ops.rope.torch_rope import TorchRealRope
from lightx2v.models.networks.minimax_h3.packing import AUDIO_CHANNELS

from .fp8_communication import FP8QKV
from .kv_cache_kernel import gather_rope_qkv, gather_transposed_v
from .streaming import CleanCacheKey, MiniMaxH3CleanStreamingPlan


class MiniMaxH3CleanKVCache:
    """One selective KV cache for conditions and clean media history.

    By default, each layer has its own attention workspace and fixed-size chunk
    slots. Compact mode shares one workspace across layers and stores only live
    chunk KV rows. Each layer keeps its own KV history.
    """

    def __init__(
        self,
        *,
        num_blocks: int,
        plan: "MiniMaxH3CleanStreamingPlan",
        compact: bool,
    ) -> None:
        self.plan = plan
        self.compact = compact
        self._retire_chunk = None
        self._buffers: list[dict["CleanCacheKey", tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(num_blocks)]
        self._prefix_keys: tuple["CleanCacheKey", ...] = ()
        self._prefix_sizes: tuple[int, ...] = ()
        self._prefix_lengths: torch.Tensor | None = None
        self._entry_key: "CleanCacheKey" | None = None
        self._persist = False
        self._chunk_rows = max(plan.chunk_row_slice(index).stop - plan.chunk_row_slice(index).start for index in range(plan.num_chunks))
        num_chunk_slots = plan.policy.sink_chunk_num + plan.policy.latest_chunk_num
        self._slot_keys: list[CleanCacheKey | None] = [None] * num_chunk_slots
        self._chunk_slot = 0
        self._chunk_storage = [None] * num_blocks
        self._prompt_storage = [None] * num_blocks
        self._workspaces = [None] * (1 if compact else num_blocks)
        self._prefix_owners: list[int | None] = []
        _, _, audio_start, audio_end = plan.chunk_specs.unbind(dim=1)
        max_audio_rows = AUDIO_CHANNELS * int((audio_end - audio_start).max())
        extra_audio_rows = (plan.policy.audio_latest_chunk_num - plan.policy.latest_chunk_num) * max_audio_rows
        fixed_rows = plan.global_position_ids.shape[0] + plan.reference_position_ids.shape[0]
        self._base_capacity = fixed_rows + num_chunk_slots * self._chunk_rows + extra_audio_rows
        # Only the first motion prompt is encoded here. Later prompts can grow
        # the workspace when their chunk begins.
        self._workspace_capacity = self._base_capacity + plan.prompt_position_ids[0].shape[0]

    def prepare(
        self,
        entry_key: "CleanCacheKey",
        prefix_keys: tuple["CleanCacheKey", ...],
        *,
        persist: bool,
    ) -> None:
        # The scheduler supplies ordered, distinct prefixes from the plan.
        kind = entry_key[0]
        self._retire_chunk = None
        if persist and kind == "prompt":
            for key in tuple(self._buffers[0]):
                if key[0] == "prompt":
                    for block in self._buffers:
                        del block[key]
            rows = self.plan.entry_position_ids(entry_key).shape[0]
            self._workspace_capacity = max(self._workspace_capacity, self._base_capacity + rows)
        elif persist and kind == "chunk":
            if self.compact:
                # The bridge stays live. The oldest recent video has its last read
                # in this commit; each layer can release it before the next runs.
                full = [key for key in prefix_keys if key[0] == "chunk"]
                if len(full) == self.plan.policy.latest_chunk_num and len(full) > 1:
                    key = full[1]
                    keep_audio = self.plan.policy.audio_latest_chunk_num > self.plan.policy.latest_chunk_num
                    self._retire_chunk = (key, self.plan.chunk_video_rows(key[1]) if keep_audio else None)
            else:
                for slot, key in enumerate(self._slot_keys):
                    if key not in self._buffers[0]:
                        self._slot_keys[slot] = entry_key
                        self._chunk_slot = slot
                        break
                else:
                    raise RuntimeError("CleanAR has no free history slot for the current chunk")
        self._prefix_keys = prefix_keys
        self._entry_key = entry_key
        self._persist = persist
        self._prefix_owners = [None] * len(self._workspaces)

    def _write_slot(self, shape, block_idx, *, device, dtypes):
        """Reserve raw KV independently of the mutable attention workspace."""
        kind = self._entry_key[0]
        if kind == "chunk" and not self.compact:
            if shape[0] > self._chunk_rows:
                raise ValueError("CleanAR chunk exceeds its reserved history slot")
            storage = self._chunk_storage[block_idx]
            if storage is None:
                slot_shape = (len(self._slot_keys), self._chunk_rows, *shape[1:])
                storage = self._chunk_storage[block_idx] = tuple(torch.empty(slot_shape, device=device, dtype=dtype) for dtype in dtypes)
            target = tuple(value[self._chunk_slot, : shape[0]] for value in storage)
        elif kind == "prompt":
            storage = self._prompt_storage[block_idx]
            if storage is None or storage[0].shape[0] < shape[0]:
                storage = self._prompt_storage[block_idx] = tuple(torch.empty(shape, device=device, dtype=dtype) for dtype in dtypes)
            target = tuple(value[: shape[0]] for value in storage)
        else:
            target = tuple(torch.empty(shape, device=device, dtype=dtype) for dtype in dtypes)
        self._buffers[block_idx][self._entry_key] = target
        return target

    def prefix_position_ids(self, current_chunk_index: int) -> torch.Tensor:
        return self.plan.prefix_position_ids(self._prefix_keys, current_chunk_index)

    def condition_prefix_position_ids(self) -> torch.Tensor:
        positions = [self.plan.entry_position_ids(key) for key in self._prefix_keys]
        if positions:
            return torch.cat(positions)
        return self.plan.global_position_ids.new_empty((0, 3))

    @torch.compiler.disable
    def get_attention_qkv(
        self,
        qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | FP8QKV,
        block_idx: int,
        *,
        attention,
        rope,
        query_freqs,
        key_freqs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | SageTransposedV]:
        """Commit clean KV and return Q/K/V in the attention backend's layout."""
        # Dictionary keys change at each chunk; keep session state outside Dynamo.
        if isinstance(qkv, FP8QKV):
            shape, device, dtype = qkv.shape, qkv.data.device, qkv.dtype
            dtypes = (dtype, dtype)
        else:
            q, k, v = qkv
            if k.ndim != 3 or q.shape != k.shape or k.shape != v.shape:
                raise ValueError("H3 QKV tensors must have matching shape [L, H, D]")
            shape, device, dtype = k.shape, k.device, q.dtype
            dtypes = (k.dtype, v.dtype)
        block = self._buffers[block_idx]
        prefix_sizes = tuple(block[key][0].shape[0] for key in self._prefix_keys)
        start = sum(prefix_sizes)
        end = start + shape[0]
        stored = self._write_slot(shape, block_idx, device=device, dtypes=dtypes) if self._persist else None
        transposed_v = isinstance(attention, SageAttn2Weight) and dtype == dtypes[0] == dtypes[1] and attention.supports_pretransposed_v(device, dtype, shape[2])
        capacity = max(self._workspace_capacity, end)
        workspace_idx = 0 if self.compact else block_idx
        workspace = self._workspaces[workspace_idx]
        if workspace is None or workspace[0].shape[0] < capacity or (workspace[1].ndim == 4) != transposed_v:
            workspace_shape = (capacity, *shape[1:])
            value_shape = (1, shape[2], shape[1], (capacity + 63) // 64 * 64) if transposed_v else workspace_shape
            workspace = self._workspaces[workspace_idx] = (
                torch.empty(workspace_shape, device=device, dtype=dtypes[0]),
                torch.empty(value_shape, device=device, dtype=dtypes[1]),
            )
            self._prefix_owners[workspace_idx] = None
        read_prefix = self._prefix_owners[workspace_idx] != block_idx
        fused = device.type == "cuda" and dtype == dtypes[0] == dtypes[1] == torch.bfloat16 and isinstance(rope, TorchRealRope) and rope.compute_dtype == torch.bfloat16 and rope.layout == "split_half"
        if fused or transposed_v:
            if self._prefix_lengths is None or self._prefix_sizes != prefix_sizes:
                # Share length metadata across layers and denoising steps. Device
                # values avoid Triton's specialization of integer tuple elements.
                self._prefix_lengths = torch.tensor(prefix_sizes, dtype=torch.int32, device=device)
                self._prefix_sizes = prefix_sizes
        if fused:
            q = gather_rope_qkv(tuple(block[key] for key in self._prefix_keys), qkv, stored, workspace, key_freqs, prefix_lengths=self._prefix_lengths, read_prefix=read_prefix)
            key = workspace[0][:end]
        else:
            q, k, v = qkv.unpack() if isinstance(qkv, FP8QKV) else qkv
            if stored is not None:
                stored[0].copy_(k)
                stored[1].copy_(v)
            if read_prefix:
                torch.cat([*(block[key][0] for key in self._prefix_keys), k], out=workspace[0][:end])
            else:
                workspace[0][start:end].copy_(k)
            if transposed_v:
                gather_transposed_v(tuple(block[key][1] for key in self._prefix_keys), v, workspace[1], prefix_lengths=self._prefix_lengths, read_prefix=read_prefix)
            elif read_prefix:
                torch.cat([*(block[key][1] for key in self._prefix_keys), v], out=workspace[1][:end])
            else:
                workspace[1][start:end].copy_(v)
            q = rope.apply_single(q, query_freqs, rotary_dim=query_freqs[0].shape[-1])
            key = rope.apply_single(workspace[0][:end], key_freqs, rotary_dim=key_freqs[0].shape[-1])
        self._prefix_owners[workspace_idx] = block_idx
        if self._retire_chunk is not None:
            self._drop_chunk(block, *self._retire_chunk)
        return q, key, SageTransposedV(workspace[1]) if transposed_v else workspace[1][:end]

    def finalize_condition(self) -> None:
        """Release condition entries disabled by the attention policy."""
        keep = set(self.plan.fixed_keys())
        for block in self._buffers:
            for key in tuple(block):
                if key[0] in {"global", "reference"} and key not in keep:
                    del block[key]
        self._prefix_keys = ()
        self._entry_key = None
        self._persist = False

    @staticmethod
    def _drop_chunk(block, key, audio_start):
        kv = block.pop(key)
        if audio_start is not None:
            block[("audio_chunk", key[1])] = tuple(tensor[audio_start:].clone() for tensor in kv)

    def retain_history_for(self, chunk_index: int) -> None:
        keep = set(self.plan.media_prefix_keys(chunk_index))
        for key in self._buffers[0].keys() - keep:
            if key[0] not in {"chunk", "audio_chunk"}:
                continue
            audio_start = self.plan.chunk_video_rows(key[1]) if ("audio_chunk", key[1]) in keep else None
            for block in self._buffers:
                self._drop_chunk(block, key, audio_start)

    def clear(self) -> None:
        self._buffers.clear()
        self._chunk_storage.clear()
        self._prompt_storage.clear()
        self._workspaces.clear()
        self._prefix_owners.clear()
        self._prefix_keys = ()
        self._prefix_sizes = ()
        self._prefix_lengths = None
        self._entry_key = None
        self._persist = False
