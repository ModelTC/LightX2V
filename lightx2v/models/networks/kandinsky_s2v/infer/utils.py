import math
from functools import wraps
from itertools import pairwise

import torch
import torch.nn.functional as F

# The temporal RoPE table spans positions [-128, 128); FramePack memory takes the negative ones.
TEMPORAL_ROPE_OFFSET = 128


def get_freqs(dim, max_period=10000.0):
    return torch.exp(-math.log(max_period) * torch.arange(start=0, end=dim, dtype=torch.float32) / dim)


def _preserve_numerics(fn):
    """Keep PyTorch's reduction and rounding behavior in the compiled visual blocks."""
    op = torch.library.custom_op(f"lightx2v::kandinsky_s2v_{fn.__name__}", fn, mutates_args=())
    op.register_fake(fn)

    @wraps(fn)
    def call(*args, **kwargs):
        if torch.compiler.is_compiling():
            return op(*args, **kwargs)
        return fn(*args, **kwargs)

    return call


@_preserve_numerics
def silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


@_preserve_numerics
def gelu(x: torch.Tensor) -> torch.Tensor:
    # Inductor can round the negative tail differently when lowering GELU to erf.
    return F.gelu(x)


@_preserve_numerics
def layer_norm(x: torch.Tensor, weight: torch.Tensor | None = None, bias: torch.Tensor | None = None) -> torch.Tensor:
    """LayerNorm in FP32, as the checkpoint keeps every norm weight in FP32."""
    return F.layer_norm(x.float(), (x.shape[-1],), weight, bias, 1e-5)


@_preserve_numerics
def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight).type_as(x)


@_preserve_numerics
def apply_rotary(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Rotate ``[tokens, heads, head_dim]`` in FP32 and cast back."""
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2).float()
    return (rope * x_).sum(dim=-1).reshape(*x.shape).to(dtype=x.dtype)


def _rope_from_args(args):
    rope = torch.stack([torch.cos(args), -torch.sin(args), torch.sin(args), torch.cos(args)], dim=-1)
    return rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4)


class RoPE1D:
    """Rotary tables over token positions; built on the CPU in FP32 and moved once."""

    def __init__(self, head_dim, max_pos):
        self.args = torch.outer(torch.arange(max_pos, dtype=torch.float32), get_freqs(head_dim // 2))

    def __call__(self, pos):
        if self.args.device != pos.device:
            self.args = self.args.to(pos.device)
        return _rope_from_args(self.args[pos])


class RoPE3D:
    """3-D rotary tables; the temporal axis spans negative positions for FramePack memory."""

    def __init__(self, axes_dims, max_pos=TEMPORAL_ROPE_OFFSET):
        self.args = []
        for i, axis_dim in enumerate(axes_dims):
            pos = torch.arange(-max_pos if i == 0 else 0, max_pos, dtype=torch.float32)
            self.args.append(torch.outer(pos, get_freqs(axis_dim // 2)))

    def __call__(self, pos, scale_factor):
        if self.args[0].device != pos[0].device:
            self.args = [args.to(pos[0].device) for args in self.args]
        duration, height, width = (len(p) for p in pos)
        args_t = self.args[0][pos[0] + TEMPORAL_ROPE_OFFSET] / scale_factor[0]
        args_h = self.args[1][pos[1]] / scale_factor[1]
        args_w = self.args[2][pos[2]] / scale_factor[2]
        args = torch.cat(
            [
                args_t.view(duration, 1, 1, -1).repeat(1, height, width, 1),
                args_h.view(1, height, 1, -1).repeat(duration, 1, width, 1),
                args_w.view(1, 1, width, -1).repeat(duration, height, 1, 1),
            ],
            dim=-1,
        )
        return _rope_from_args(args).flatten(0, 2)


def audio_group_lengths(num_audio_tokens, duration):
    """The first latent frame takes one speech token; the remaining frames split the rest evenly."""
    if duration < 2 or num_audio_tokens < duration:
        raise ValueError(f"{num_audio_tokens} speech tokens cannot cover {duration} latent frames")
    rest = num_audio_tokens - 1
    bounds = [rest * i // (duration - 1) for i in range(duration)]
    return [1] + [end - start for start, end in pairwise(bounds)]


def audio_group_index(num_audio_tokens, duration, device):
    """Padded gather index ``[duration, max_len]`` of each frame's speech tokens and the mask of real ones."""
    lengths = audio_group_lengths(num_audio_tokens, duration)
    starts = [sum(lengths[:i]) for i in range(duration)]
    positions = torch.arange(max(lengths), device=device)
    mask = positions < torch.tensor(lengths, device=device)[:, None]
    # The last group is the longest, so every padded index stays in range.
    index = torch.tensor(starts, device=device)[:, None] + positions
    return index, mask


def audio_rope_pos(num_audio_tokens, duration, device):
    lengths = torch.tensor(audio_group_lengths(num_audio_tokens, duration), device=device)
    return torch.arange(duration, device=device).repeat_interleave(lengths).to(torch.int32)


class FrameAlignedPlan:
    """Where this rank's noisy tokens sit on the ``[frame, token]`` grid of the speech cross-attention.

    Each latent frame attends only to its own speech tokens. Without sequence parallelism the noisy rows are the
    whole grid. Under Ulysses a rank holds a contiguous slice of the packed sequence that may start and end
    mid-frame, so its rows are scattered into the frames they touch and the grid's padding rows are dropped.
    """

    def __init__(self, local_start, local_end, num_clean_tokens, duration, tokens_per_frame, kv_index, kv_mask):
        noisy_end = num_clean_tokens + duration * tokens_per_frame
        start, end = max(local_start, num_clean_tokens), min(local_end, noisy_end)
        self.row_start = max(start - local_start, 0)
        self.row_end = max(end - local_start, self.row_start)
        self.tokens_per_frame = tokens_per_frame
        self.scatter_index = None
        if self.row_end == self.row_start:
            return
        first_frame = (start - num_clean_tokens) // tokens_per_frame
        last_frame = (end - 1 - num_clean_tokens) // tokens_per_frame
        self.num_frames = last_frame - first_frame + 1
        self.kv_index = kv_index[first_frame : last_frame + 1]
        self.kv_mask = kv_mask[first_frame : last_frame + 1, None, None, :]
        offset = start - num_clean_tokens - first_frame * tokens_per_frame
        num_rows = self.row_end - self.row_start
        if offset or num_rows != self.num_frames * tokens_per_frame:
            self.scatter_index = torch.arange(offset, offset + num_rows, device=kv_index.device)

    @property
    def empty(self):
        return self.row_end == self.row_start

    def to_grid(self, rows):
        if self.scatter_index is not None:
            grid = rows.new_zeros(self.num_frames * self.tokens_per_frame, *rows.shape[1:])
            rows = grid.index_copy(0, self.scatter_index, rows)
        return rows.reshape(self.num_frames, self.tokens_per_frame, *rows.shape[1:])

    def from_grid(self, grid):
        # Reshaped rather than flattened: the attention squeezes a grid of one frame.
        rows = grid.reshape(self.num_frames * self.tokens_per_frame, -1)
        if self.scatter_index is not None:
            rows = rows.index_select(0, self.scatter_index)
        return rows
