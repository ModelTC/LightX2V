"""Solar's four-evaluation DMD sampler and block-causal clean commits."""

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file

from lightx2v.models.networks.minimax_h3.infer.autoregressive.solarrenderer.packing import build_solar_layout, causal_document, layout_to_device
from lightx2v.models.networks.minimax_h3.packing import KEYFRAME_NOISE_AUG, audio_latent_num_frames, patchify_video_latents, unpatchify_video_tokens, video_latent_num_frames
from lightx2v.models.schedulers.scheduler import BaseScheduler


def shifted_sigmas(steps, shift):
    base = np.linspace(1, 0, steps + 1, dtype=np.float32)
    return np.asarray(shift * base / (1 + (shift - 1) * base), dtype=np.float32)


def renoise(current, velocity, sigma, sigma_next, noise):
    clean = current + float(sigma) * velocity.float()
    return (1 - float(sigma_next)) * clean + float(sigma_next) * noise


class SolarScheduler(BaseScheduler):
    def __init__(self, config):
        super().__init__(config)
        self.video_sigmas = shifted_sigmas(self.infer_steps, 12)
        self.silence = load_file(config["silence_latents_path"], device="cpu")
        self.cache = {}
        self.kv_buffers = {}
        self.clear()

    def draw(self, shape):
        value = torch.randn(shape, generator=self.generator, device=self.device, dtype=torch.float32)
        if dist.is_initialized():
            dist.broadcast(value, src=0)
        return value

    def _silence_rows(self, pixel_frames):
        length = audio_latent_num_frames(pixel_frames)
        source = self.silence["silence_158f" if pixel_frames <= 158 else "silence_170f"].to(self.device).float()
        if length > source.shape[-1]:
            middle = source[..., source.shape[-1] // 2 : source.shape[-1] // 2 + 1].expand(*source.shape[:-1], length - 40)
            source = torch.cat((source[..., :20], middle, source[..., -20:]), dim=-1)
        return source[..., :length].transpose(1, 2).reshape(-1, 32).contiguous()

    def prepare(self, seed, num_frames, height, width, text_token_tags, observations):
        self.clear()
        self.device = observations[0].device
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.frames = video_latent_num_frames(num_frames)
        self.height, self.width = height // 16, width // 16
        self.shape = (1, 24, self.frames, self.height, self.width)
        self.full_layout = build_solar_layout(text_token_tags.cpu(), self.frames, self.height, self.width, audio_latent_num_frames(num_frames), len(observations) == 2)
        self.audio_clean = self._silence_rows(num_frames)
        condition_rows = []
        for clean in observations:
            clean = clean.float()
            condition_rows.append(patchify_video_latents(KEYFRAME_NOISE_AUG * clean + (1 - KEYFRAME_NOISE_AUG) * self.draw(clean.shape)))
        self.condition_rows = torch.cat(condition_rows)
        self.audio_latents = KEYFRAME_NOISE_AUG * self.audio_clean + (1 - KEYFRAME_NOISE_AUG) * self.draw(self.audio_clean.shape)
        self.all_audio_latents = self.audio_latents
        self.latents = torch.zeros(self.shape, device=self.device)
        self.is_warmup_step = False

    def append_structure_chunk(self, clean):
        """Fill the next structure rows, which initially contain only the original jitter."""
        start = self.encoded_structure_frames
        end = start + clean.shape[2]
        if end > self.frames:
            raise ValueError("Streamed structure exceeds the requested latent frame count")
        rows_per_frame = self.height * self.width // 4
        self.condition_rows[start * rows_per_frame : end * rows_per_frame].add_(patchify_video_latents(KEYFRAME_NOISE_AUG * clean.float()))
        self.encoded_structure_frames = end

    def prepare_chunk(self, chunk_index):
        self.chunk_index = chunk_index
        self.chunk_rope = None
        layout, self.segment_plan, pick, self.row_times, self.target_span, self.frame_span, audio_pick, self.source_rows = causal_document(
            self.full_layout, self.frames, self.height, self.width, chunk_index
        )
        self.layout_cpu, self.layout = layout, layout_to_device(layout, self.device)
        self.condition = self.condition_rows.index_select(0, pick.to(self.device))
        self.audio_latents = self.all_audio_latents.index_select(0, audio_pick.to(self.device))
        f0, f1 = self.frame_span
        self.current = self.draw((1, 24, f1 - f0, self.height, self.width))
        self.history_chunks = tuple(range(max(0, chunk_index - 5), chunk_index))
        self.clean_phase = False
        # No later request or chunk can observe evicted history.
        for layers in self.cache.values():
            for old in list(layers):
                if old < chunk_index - 5:
                    del layers[old]

    def _set_times(self, times):
        values, inverse = np.unique(times, return_inverse=True)
        self.unique_timesteps_cpu = torch.from_numpy(values.astype(np.float32))
        self.unique_timesteps = self.unique_timesteps_cpu.to(self.device)
        self.timestep_indices = torch.from_numpy(inverse.reshape(-1).astype(np.int64)).to(self.device)

    def step_pre(self, step_index, *, warmup=False):
        self.step_index = int(step_index)
        self.is_warmup_step = warmup
        video_time = float(np.float32(1) - self.video_sigmas[step_index])
        times = self.row_times.copy()
        times[slice(*self.target_span)] = video_time
        self._set_times(times)
        self.video_latents = torch.cat((self.condition, patchify_video_latents(self.current)))
        self.video_noise_pred = self.audio_noise_pred = None

    def step_post(self):
        if self.video_noise_pred is None:
            raise RuntimeError("Solar transformer did not produce a velocity")
        offset = 0 if self.condition_cache is not None else self.layout.num_condition_video_rows
        rows = self.video_noise_pred[offset:]
        velocity = unpatchify_video_tokens(rows, self.current.shape[2], self.height, self.width).float()
        if not torch.isfinite(velocity).all():
            raise FloatingPointError("SolarRenderer predicted NaN/Inf velocity")
        sigma, next_sigma = self.video_sigmas[self.step_index : self.step_index + 2]
        if self.step_index == self.infer_steps - 1:
            self.current = self.current + float(sigma) * velocity
        else:
            self.current = renoise(self.current, velocity, sigma, next_sigma, self.draw(self.current.shape))

    def finish_chunk(self):
        f0, f1 = self.frame_span
        self.latents[:, :, f0:f1] = self.current

    def prepare_commit(self):
        jitter = self.draw(self.current.shape)
        clean = KEYFRAME_NOISE_AUG * self.current + (1 - KEYFRAME_NOISE_AUG) * jitter
        self.video_latents = torch.cat((self.condition, patchify_video_latents(clean)))
        self._set_times(self.row_times)
        self.clean_phase = True
        self.step_index = self.infer_steps

    def clear(self):
        self.cache.clear()
        self.kv_buffers.clear()
        self.refined_text = None
        self.chunk_rope = None
        self.condition_cache = None
        for name in (
            "current",
            "latents",
            "video_latents",
            "audio_latents",
            "audio_clean",
            "all_audio_latents",
            "video_noise_pred",
            "audio_noise_pred",
            "condition_rows",
            "condition",
            "layout",
            "layout_cpu",
            "source_rows",
            "full_layout",
            "unique_timesteps",
            "unique_timesteps_cpu",
            "timestep_indices",
            "generator",
            "segment_plan",
            "row_times",
        ):
            setattr(self, name, None)
        self.clean_phase = False
        self.step_index = 0
        self.history_chunks = ()
        self.encoded_structure_frames = 0
