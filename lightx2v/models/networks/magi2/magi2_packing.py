# SPDX-License-Identifier: Apache-2.0
"""Official MAGI-2 multimodal sequence layout, shared-clock 4-axis RoPE coords, and SP sharding."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from lightx2v_platform.ops.magi2 import backend

from .output_spec import MAGI2_AUDIO_DOWNSAMPLE, MAGI2_AUDIO_LATENT_FPS, MAGI2_AUDIO_SAMPLE_RATE, MAGI2_FPS, MAGI2_FRAME_RATES, MAGI2_SIZES
from .packing import MAGI2_MODALITY_AUDIO, MAGI2_MODALITY_TEXT, MAGI2_MODALITY_VIDEO

MAGI2_TIME_POS_FPS: float = 5.0
MAGI2_REFERENCE_VIDEO_FPS: float = 12.5
MAGI2_TIME_CHANNEL_DIM: int = 64
_SEQUENCE_ALIGNMENT = getattr(backend, "sequence_alignment", 1)
_CPU_COORDINATE_AXES = getattr(backend, "cpu_coordinate_axes", False)
_SUPPORTS_REPEAT_INTERLEAVE = getattr(backend, "supports_repeat_interleave", True)


def _snap_frames(frames: float) -> float:
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def tail_frames(fps: float) -> int:
    """The 25 fps preset repeats the last decoded frame once. At 12.5 fps the decoder already covers the clip."""
    if fps not in MAGI2_FRAME_RATES:
        raise ValueError(f"Unsupported MAGI-2 fps {fps!r}, expected one of {MAGI2_FRAME_RATES}")
    return int(fps == 25.0)


def latent_lengths(seconds: float, stride: int = 4, *, fps: float = MAGI2_FPS) -> tuple[int, int]:
    """Choose the shortest decodable clip covering the request and enough audio for all saved frames."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Duration must be positive and finite, got {seconds}")
    tail = tail_frames(fps)
    video = max(1, math.ceil((_snap_frames(seconds * fps) - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    audio = max(1, math.ceil(clip * MAGI2_AUDIO_SAMPLE_RATE / MAGI2_AUDIO_DOWNSAMPLE))
    return video, audio


def resolve_wh(*, resolution: str = "720p", aspect_ratio: str = "16:9", size: list[int] | tuple[int, int] | None = None) -> tuple[int, int]:
    """Resolve (width, height) from the preset or an explicit LightX2V size in [height, width] order."""
    if resolution not in MAGI2_SIZES:
        raise ValueError(f"Unsupported resolution {resolution!r}, choose from {list(MAGI2_SIZES)}")
    presets = MAGI2_SIZES[resolution]
    if aspect_ratio not in presets:
        raise ValueError(f"Unsupported aspect_ratio {aspect_ratio!r}, choose from {list(presets)}")
    if size:
        if len(size) != 2 or any(type(v) is not int or v <= 0 or v % 16 for v in size):
            raise ValueError(f"MAGI-2 size must be [height, width] in positive multiples of 16, got {size}")
        h, w = size
        return w, h
    return presets[aspect_ratio]


@dataclass
class Magi2References:
    """Reference latents in slot order per modality kind."""

    audios: list[torch.Tensor] = field(default_factory=list)  # [T, 64]
    images: list[torch.Tensor] = field(default_factory=list)  # [C, 1, h, w]
    videos: list[torch.Tensor] = field(default_factory=list)  # [C, t, h, w]
    audio_parents: list[int] = field(default_factory=list)


def flatten_video_tokens(latent: torch.Tensor) -> torch.Tensor:
    """`[C, T, H, W]` -> `[T * H * W, C]`."""
    return latent.flatten(1).transpose(0, 1)


def sinusoidal_embedding_1d_scaled(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Official MAGI-2 sinusoidal diffusion-time embedding for `position` in `[0, 1]`."""
    pos = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=pos.device) / half)
    args = pos[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def get_coords(
    shape: tuple[int, int, int],
    ref_shape: tuple[int, int, int],
    time_positions: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """`[T*H*W, 9]` coords `(t, h, w, T, H, W, ref_T, ref_H, ref_W)`."""
    t_dim, h_dim, w_dim = shape
    if _CPU_COORDINATE_AXES and (t_dim == 0 or h_dim == 0 or w_dim == 0):
        return torch.empty((0, 9), device=device, dtype=torch.float32)

    def axis(length):
        if _CPU_COORDINATE_AXES:
            return torch.arange(length, dtype=torch.float32, device="cpu").to(device)
        return torch.arange(length, dtype=torch.float32, device=device)

    t_vals = axis(t_dim) if time_positions is None else time_positions.float()
    grid = torch.meshgrid(t_vals, axis(h_dim), axis(w_dim), indexing="ij")
    flat = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([t_dim, h_dim, w_dim, *ref_shape], device=device, dtype=torch.float32)
    return torch.cat([flat, meta.expand(flat.shape[0], -1)], dim=-1)


def to_4axis(coords: torch.Tensor, text_pos: torch.Tensor, *, zero_thw: bool = False) -> torch.Tensor:
    """Prepend the text-order axis to 9D coords to produce 10D multimodal coords."""
    thw = torch.zeros_like(coords[:, :3]) if zero_thw else coords[:, :3]
    return torch.cat([text_pos[:, None].float(), thw, coords[:, 3:]], dim=-1)


class _SharedClock:
    """Positions on the shared video/audio time axis (`time_pos_fps` units per second)."""

    def __init__(
        self,
        *,
        stride: int,
        audio_latent_fps: float,
        time_pos_fps: float,
        device: torch.device,
    ) -> None:
        self.stride = stride
        self.audio_latent_fps = audio_latent_fps
        self.time_pos_fps = time_pos_fps
        self.device = device

    def video_seconds(self, latent_t: int, fps: float) -> float:
        if latent_t <= 0:
            return 0.0
        return (1.0 + (latent_t - 1) * self.stride) / fps

    def audio_seconds(self, n: int) -> float:
        return n / self.audio_latent_fps if n > 0 else 0.0

    def video_positions(self, latent_t: int, fps: float, seconds: float | None = None) -> torch.Tensor:
        sec = self.video_seconds(latent_t, fps) if seconds is None else seconds
        zero = torch.zeros(1, device=self.device, dtype=torch.float32)
        if latent_t == 1:
            return zero
        chunk = (sec - 1.0 / fps) / (latent_t - 1)
        idx = torch.arange(latent_t - 1, device=self.device, dtype=torch.float32)
        return torch.cat([zero, 1.0 / fps + chunk * (idx + 0.5)]) * self.time_pos_fps

    def audio_positions(self, n: int, start: float, seconds: float | None = None) -> torch.Tensor:
        idx = torch.arange(n, device=self.device, dtype=torch.float32)
        step = 1.0 / self.audio_latent_fps if seconds is None else seconds / n
        return start + (idx + 0.5) * step * self.time_pos_fps


def build_multimodal_coords(
    *,
    grid: tuple[int, int, int],
    fps: float,
    stride: int,
    audio_len: int,
    text_len: int,
    refs: Magi2References,
    audio_latent_fps: float,
    time_pos_fps: float,
    device: torch.device,
) -> list[torch.Tensor]:
    """Grouped 4-axis multimodal coordinates matching official MAGI-2 `data_proxy._coords`."""
    clock = _SharedClock(stride=stride, audio_latent_fps=audio_latent_fps, time_pos_fps=time_pos_fps, device=device)
    t_dim, h_dim, w_dim = grid
    seconds = max(clock.video_seconds(t_dim, fps), clock.audio_seconds(audio_len))
    coords: list[torch.Tensor] = []
    cursor = 0

    def add(value: torch.Tensor, group: int, *, is_text: bool = False) -> None:
        n = value.shape[0]
        axis = torch.arange(group, group + n, device=device) if is_text else torch.full((n,), group, device=device)
        coords.append(to_4axis(value, axis, zero_thw=is_text))

    add(get_coords((t_dim, h_dim, w_dim), (t_dim, h_dim, w_dim), clock.video_positions(t_dim, fps, seconds), device), cursor)
    cursor += 1
    if audio_len:
        audio_t = clock.audio_positions(audio_len, 0.0, seconds)
        add(get_coords((audio_len, 1, 1), (audio_len, 1, 1), audio_t, device), cursor)
        cursor += 1
    if text_len:
        add(get_coords((text_len, 1, 1), (1, 1, 1), device=device), cursor, is_text=True)
        cursor += text_len + 1

    paired = {p: k for k, p in enumerate(refs.audio_parents) if p != -1}
    slots: list[tuple[tuple[str, int], float]] = [(("audio", k), clock.audio_seconds(audio.shape[0])) for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents)) if parent == -1]
    slots += [(("image", k), 0.0) for k in range(len(refs.images))]
    for k, video in enumerate(refs.videos):
        span = clock.video_seconds(video.shape[1], MAGI2_REFERENCE_VIDEO_FPS)
        if k in paired:
            span = max(span, clock.audio_seconds(refs.audios[paired[k]].shape[0]))
        slots.append((("video", k), span))

    where: dict[tuple[str, int], tuple[int, float]] = {}
    start = (seconds + 1.0) * time_pos_fps
    for key, span in slots:
        where[key] = (cursor, start)
        cursor += 1
        start += (span + 1.0) * time_pos_fps

    for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents)):
        group, t0 = where[("audio", k) if parent == -1 else ("video", parent)]
        n = audio.shape[0]
        add(get_coords((n, 1, 1), (n, 1, 1), clock.audio_positions(n, t0), device), group)
    for k, image in enumerate(refs.images):
        group, t0 = where[("image", k)]
        h, w = image.shape[-2:]
        add(get_coords((1, h, w), (1, h, w), torch.tensor([t0], device=device, dtype=torch.float32), device), group)
    for k, video in enumerate(refs.videos):
        group, t0 = where[("video", k)]
        t, h, w = video.shape[1:]
        add(get_coords((t, h, w), (t, h, w), t0 + clock.video_positions(t, MAGI2_REFERENCE_VIDEO_FPS), device), group)
    return coords


class Magi2OfficialSequence:
    """Pre-packed multimodal sequence for one official MAGI-2 request (zero syncs inside denoising loop).

    Row order: `[video] [audio] [text] [ref audios] [ref images] [ref videos] [pad]`.
    """

    def __init__(
        self,
        *,
        grid: tuple[int, int, int],
        audio_len: int,
        text: torch.Tensor,
        refs: Magi2References,
        device: torch.device,
        sp_size: int = 1,
        sp_rank: int = 0,
        fps: float = MAGI2_FPS,
        stride: int = 4,
        time_channel_dim: int = MAGI2_TIME_CHANNEL_DIM,
        audio_latent_fps: float = MAGI2_AUDIO_LATENT_FPS,
        time_pos_fps: float = MAGI2_TIME_POS_FPS,
    ) -> None:
        self.grid = tuple(grid)
        self.device = device
        self.time_channel_dim = time_channel_dim
        self.sp_size = sp_size
        self.sp_rank = sp_rank

        self.V = math.prod(grid)
        self.A = int(audio_len)
        self.L = int(text.shape[0])
        self.hw = grid[1] * grid[2]

        chunks: list[tuple[int, torch.Tensor]] = [(MAGI2_MODALITY_AUDIO, a) for a in refs.audios]
        chunks += [(MAGI2_MODALITY_VIDEO, flatten_video_tokens(i)) for i in refs.images]
        chunks += [(MAGI2_MODALITY_VIDEO, flatten_video_tokens(v)) for v in refs.videos]

        sizes = [self.V, self.A, self.L] + [rows.shape[0] for _, rows in chunks]
        # These global boundaries survive the sequence-to-head exchange. Local
        # modality IDs cannot distinguish a reference image from generated video.
        self.segment_lengths = tuple(sizes)
        self.sparse_blocks: torch.Tensor | None = None
        self.valid = sum(sizes)
        pad_unit = sp_size * _SEQUENCE_ALIGNMENT
        self.total = math.ceil(self.valid / pad_unit) * pad_unit
        pad = self.total - self.valid

        modality_kinds = [MAGI2_MODALITY_VIDEO, MAGI2_MODALITY_AUDIO, MAGI2_MODALITY_TEXT] + [m for m, _ in chunks] + [MAGI2_MODALITY_TEXT]
        # Shapes are known on the host. Prepare row indices once for every denoising step.
        full_modality = torch.repeat_interleave(
            torch.tensor(modality_kinds, dtype=torch.long, device="cpu"),
            torch.tensor(sizes + [pad], dtype=torch.long, device="cpu"),
        )
        pad_coords = to_4axis(get_coords((pad, 1, 1), (pad, 1, 1), device=device), torch.zeros(pad, device=device), zero_thw=True)
        full_coords = torch.cat(
            build_multimodal_coords(
                grid=self.grid,
                fps=fps,
                stride=stride,
                audio_len=self.A,
                text_len=self.L,
                refs=refs,
                audio_latent_fps=audio_latent_fps,
                time_pos_fps=time_pos_fps,
                device=device,
            )
            + [pad_coords],
            dim=0,
        )

        # Static reference latent buffer for the full sequence, then slice once for this SP rank.
        full_static_x = torch.zeros(self.total, 64, dtype=torch.float32, device=device)
        offset = self.V + self.A + self.L
        for _, rows in chunks:
            n_rows = rows.shape[0]
            full_static_x[offset : offset + n_rows, : rows.shape[1]] = rows.float()
            offset += n_rows
        full_text = torch.cat([text.to(device=device), text.new_zeros(pad, text.shape[1], device=device)], dim=0)

        share = self.total // sp_size
        self.local_start = sp_rank * share
        self.local_end = (sp_rank + 1) * share
        self.local_len = share

        is_text = full_modality == MAGI2_MODALITY_TEXT
        text_lo = int(is_text[: self.local_start].sum().item())
        text_hi = int(is_text[: self.local_end].sum().item())

        from .kernels import cached_modality_runs

        local_ids = full_modality[self.local_start : self.local_end]
        self.local_modality = local_ids.to(device)
        self.local_rows = {kind: (local_ids == kind).nonzero().flatten().to(device) for kind in set(modality_kinds)}
        cached_modality_runs(self.local_modality, host_ids=local_ids)
        self.local_coords = full_coords[self.local_start : self.local_end].contiguous()
        self.local_static_x = full_static_x[self.local_start : self.local_end].contiguous()
        self.local_text = full_text[text_lo:text_hi].contiguous()

        # Precompute exact local overlap ranges for dynamic video & audio rows (zero runtime syncs).
        self._v_dst_lo = max(0, 0 - self.local_start)
        self._v_dst_hi = min(self.local_len, self.V - self.local_start)
        self._v_src_lo = max(0, self.local_start)
        self._v_src_hi = min(self.V, self.local_end)

        a_global_lo, a_global_hi = self.V, self.V + self.A
        self._a_dst_lo = max(0, a_global_lo - self.local_start)
        self._a_dst_hi = min(self.local_len, a_global_hi - self.local_start)
        self._a_src_lo = max(0, self.local_start - a_global_lo)
        self._a_src_hi = min(self.A, self.local_end - a_global_lo)

        self._valid_local_end = max(0, min(self.local_len, self.valid - self.local_start))

    def build_local_step_inputs(
        self,
        *,
        video_tokens: torch.Tensor,
        video_t_per_frame: torch.Tensor,
        audio_tokens: torch.Tensor | None,
        audio_t: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build `(x_local [s, 64], time_features_local [s, time_channel_dim])` for one step."""
        x_local = self.local_static_x.clone()
        raw_t = torch.zeros(self.local_len, dtype=torch.float32, device=self.device)

        if self._v_src_hi > self._v_src_lo:
            v_slice = video_tokens[self._v_src_lo : self._v_src_hi]
            x_local[self._v_dst_lo : self._v_dst_hi, : v_slice.shape[1]] = v_slice.float()
            # Map token indices to frame indices via integer division by H*W.
            frame_times = video_t_per_frame.float().to(self.device)
            v_all_t = frame_times.repeat_interleave(self.hw) if _SUPPORTS_REPEAT_INTERLEAVE else frame_times.unsqueeze(-1).expand(-1, self.hw).reshape(-1)
            raw_t[self._v_dst_lo : self._v_dst_hi] = v_all_t[self._v_src_lo : self._v_src_hi]

        if audio_tokens is not None and self._a_src_hi > self._a_src_lo:
            a_slice = audio_tokens[self._a_src_lo : self._a_src_hi]
            x_local[self._a_dst_lo : self._a_dst_hi, : a_slice.shape[1]] = a_slice.float()
            raw_t[self._a_dst_lo : self._a_dst_hi] = float(audio_t)

        time_features = sinusoidal_embedding_1d_scaled(self.time_channel_dim, raw_t)
        if self._valid_local_end < self.local_len:
            time_features[self._valid_local_end :] = 0.0
        return x_local, time_features
