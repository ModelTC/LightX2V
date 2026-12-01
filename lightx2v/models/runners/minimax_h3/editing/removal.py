import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from lightx2v.models.networks.minimax_h3.packing import FPS, FRAMES_PER_CHUNK, LATENTS_PER_CHUNK, audio_latent_num_frames
from lightx2v.models.networks.minimax_h3.packing_ref2av import MiniMaxH3PreparedReference, decode_reference_video
from lightx2v.models.schedulers.minimax_h3.editing import WINDOW_FRAMES, H3PersonRemovalScheduler
from lightx2v.utils.image_io import load_rgb_image
from lightx2v.utils.request_defaults import get_input_value
from lightx2v_platform.base.global_var import AI_DEVICE

REMOVAL_PROMPT = "Remove the green-masked person and reconstruct the background. Preserve the rest of the video, including its camera motion and frame timing."


def removal_windows(frame_count):
    """Yield (start, stop, first new frame); keep the final window full whenever possible."""
    start, written = 0, 0
    while written < frame_count:
        stop = min(start + WINDOW_FRAMES, frame_count)
        yield start, stop, written
        written = stop
        stride = WINDOW_FRAMES - 1
        start = max(stride, min(start + stride, frame_count - WINDOW_FRAMES))


class H3PersonRemovalMixin:
    """Edit successive source-aligned windows using the generated boundary as their clean anchor."""

    supported_lora_modes = ("merge",)

    def init_scheduler(self):
        self.scheduler = H3PersonRemovalScheduler(self.config)

    def _run_input_encoder_local_h3(self):
        request = self.input_info
        if not request.video_path or not request.image_path:
            raise ValueError("Person removal requires a green-masked video_path and a clean first-frame image_path")
        if request.num_frames is not None and request.num_frames < 1:
            raise ValueError("num_frames must be positive")
        duration = request.num_frames / FPS if request.num_frames else None
        frames, fps, _ = decode_reference_video(request.video_path, max_duration=duration, include_audio=False)
        if abs(fps - FPS) > 0.001:
            raise ValueError(f"Person removal expects a {FPS} fps guide, got {fps:g}")
        if request.num_frames is not None and request.num_frames > len(frames):
            raise ValueError(f"Requested {request.num_frames} frames but the guide contains {len(frames)}")
        anchor = load_rgb_image(request.image_path)
        height, width = frames.shape[1:3]
        self.scheduler._validate_geometry(WINDOW_FRAMES, height, width)
        if anchor.size != (width, height) or (request.size and tuple(request.size) != (height, width)):
            raise ValueError(f"Clean first frame and requested size must match the masked guide ({width}x{height})")
        return {"guide": frames[: request.num_frames], "anchor": anchor}

    def _window_conditioning(self, guide, anchor, history):
        self.clear_conditioning_state()
        self.request_num_frames, self.request_height, self.request_width = guide.shape[:3]
        self.prepared_references = []
        if history is not None:
            frames, waveform = history
            boundary = frames[:, :, -1:]
            anchor = Image.fromarray(self._video_to_uint8_frames(boundary)[0].numpy())
            # H3's clip encoder drops trailing tokens. Encode a full 22-frame clip
            # to obtain all five history tokens from its first 17 frames.
            padded = torch.cat((frames[:, :, :-1], boundary.expand(-1, -1, LATENTS_PER_CHUNK, -1, -1)), dim=2)
            past_video = self.video_vae.encode_condition(padded, video=True)[:, :, :LATENTS_PER_CHUNK]
            self.condition_video_latents = [past_video, self.video_vae.encode_condition(boundary)]
            audio = self.audio_vae.encode(waveform)
            past_audio, boundary_audio = audio.split([audio.shape[-1] - audio_latent_num_frames(1), audio_latent_num_frames(1)], dim=-1)
            self.condition_audio_latents = [past_audio, boundary_audio]
            self.prepared_references.append(
                MiniMaxH3PreparedReference(
                    "video", has_audio=True, num_latent_frames=past_video.shape[2], latent_height=past_video.shape[3], latent_width=past_video.shape[4], num_audio_latents=past_audio.shape[-1]
                )
            )

        image_ref = MiniMaxH3PreparedReference("image", image=anchor)
        guide_ref = MiniMaxH3PreparedReference("video", frames=guide)
        prompt = " ".join(filter(None, (REMOVAL_PROMPT, self.input_info.prompt)))
        text = self.text_encoders[0].infer(prompt, references=[image_ref, guide_ref])
        pixels = torch.from_numpy(guide.copy()).permute(3, 0, 1, 2).unsqueeze(0).float().div_(255)
        self.condition_video_latents.append(self.video_vae.encode_condition(pixels, video=True))
        return {"text_encoder_output": text}

    def _window_history(self, start, video, audio):
        rate = self.audio_vae.sampling_rate
        first, end = start - FRAMES_PER_CHUNK, start + 1
        a, b = round(first * rate / FPS), round(end * rate / FPS)
        if video is not None:
            frames, waveform = video[:, :, first:end], audio[0, :, a:b]
        if self.video_vae.decode_parallel:
            if video is None:
                frames = torch.empty(1, 3, end - first, self.request_height, self.request_width, dtype=torch.float32)
                waveform = torch.empty(2, b - a, dtype=torch.float32)
            frames, waveform = frames.to(AI_DEVICE).contiguous(), waveform.to(AI_DEVICE).contiguous()
            dist.broadcast(frames, src=0)
            dist.broadcast(waveform, src=0)
        return frames.cpu(), waveform.cpu()

    def run_main(self):
        guide, anchor = self.inputs["guide"], self.inputs["anchor"]
        seed = self.input_info.seed
        self.gen_video = self.gen_audio = None
        try:
            self._ensure_vae_loaded()
            rate = self.audio_vae.sampling_rate
            count, height, width = guide.shape[:3]
            if not self.video_vae.decode_parallel or dist.get_rank() == 0:
                self.gen_video = torch.empty(1, 3, count, height, width, dtype=torch.float32)
                self.gen_audio = torch.empty(1, 2, round(count * rate / FPS), dtype=torch.float32)
            for index, (start, stop, written) in enumerate(removal_windows(count)):
                history = self._window_history(start, self.gen_video, self.gen_audio) if start else None
                window = guide[start:stop]
                if len(window) < WINDOW_FRAMES:
                    window = np.concatenate((window, np.repeat(window[-1:], WINDOW_FRAMES - len(window), axis=0)))
                self.input_info.seed = (seed + index) % (1 << 64)
                self.inputs = self._window_conditioning(window, anchor, history)
                video, audio = self.run_denoising_window()
                if self.gen_video is not None:
                    self.gen_video[:, :, written:stop] = video[:, :, written - start : stop - start]
                    offset, left, right = (round(i * rate / FPS) for i in (start, written, stop))
                    self.gen_audio[..., left:right] = audio[..., left - offset : right - offset]
            if self.gen_audio is not None:
                self.gen_audio.zero_()
            return self.process_images_after_vae_decoder()
        finally:
            self.input_info.seed = seed
            try:
                self._release_low_memory_vae()
            finally:
                self.gen_video = self.gen_audio = None
                self.end_run()

    def run_warmup(self):
        height, width = get_input_value(self.config, "size", (480, 480))
        self.input_info = self.prepare_request({"seed": 0, "return_result_tensor": True})
        anchor = Image.new("RGB", (width, height))
        self.inputs = {"guide": np.broadcast_to(np.asarray(anchor), (WINDOW_FRAMES + 1, height, width, 3)), "anchor": anchor}
        try:
            self.run_main()
        finally:
            self.clear_warmup_state()
