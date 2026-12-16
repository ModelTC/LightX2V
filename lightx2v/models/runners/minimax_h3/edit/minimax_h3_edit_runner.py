import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image, ImageOps
from loguru import logger

from lightx2v.models.networks.minimax_h3.packing import CANVAS_MULTIPLE, FPS, FRAMES_PER_CHUNK, LATENTS_PER_CHUNK, MAX_PIXELS, audio_latent_num_frames, validate_t2av_geometry
from lightx2v.models.networks.minimax_h3.packing_ref2av import MiniMaxH3PreparedReference, decode_reference_audio, decode_reference_video, prepare_reference_waveform, resample_reference_frames
from lightx2v.models.runners.minimax_h3.edit.config import REFERENCE_EDIT_MODES
from lightx2v.models.runners.minimax_h3.edit.reference import iter_reference_requests, prepare_reference_edit
from lightx2v.models.runners.minimax_h3.edit.request_spec import MAX_GUIDE_FRAMES
from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
from lightx2v.models.schedulers.minimax_h3.edit.scheduler import WINDOW_FRAMES, H3HeadSwapScheduler, H3PersonRemovalScheduler, H3ReferenceEditScheduler
from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio
from lightx2v.utils.image_io import load_rgb_image
from lightx2v.utils.ltx2_media_io import encode_video
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.request_defaults import get_input_value
from lightx2v.utils.utils import resize_resampling_frames
from lightx2v_platform.base.global_var import AI_DEVICE


@RUNNER_REGISTER("minimax_h3_edit")
class MiniMaxH3EditRunner(MiniMaxH3Runner):
    """Run FL2AV remake or the configured Ref2AV video edit."""

    supported_lora_modes = ("merge",)
    _REMOVAL_PROMPT = "Remove the green-masked person and reconstruct the background. Preserve the rest of the video, including its camera motion and frame timing."

    def __init__(self, config):
        self.edit_mode = config["edit_mode"]
        super().__init__(config)

    def prepare_request(self, request_data):
        request = super().prepare_request(request_data)
        if self.edit_mode in REFERENCE_EDIT_MODES and (len(request.video_path or ()) != 1 or not request.image_path):
            raise ValueError(f"{self.edit_mode} requires one source video and at least one reference image")
        return request

    def init_scheduler(self):
        if self.edit_mode == "swap":
            self.scheduler = H3HeadSwapScheduler(self.config)
        elif self.edit_mode == "removal":
            self.scheduler = H3PersonRemovalScheduler(self.config)
        elif self.edit_mode in REFERENCE_EDIT_MODES:
            self.scheduler = H3ReferenceEditScheduler(self.config)
        else:
            super().init_scheduler()

    def _run_input_encoder_local_h3(self):
        if self.edit_mode == "swap":
            return self._prepare_swap_inputs()
        if self.edit_mode == "removal":
            return self._prepare_removal_inputs()
        if self.edit_mode in REFERENCE_EDIT_MODES and self.input_info.video_path:
            return prepare_reference_edit(self.input_info, self.audio_vae.sampling_rate)
        inputs = super()._run_input_encoder_local_h3()
        if self.edit_mode == "remake":
            inputs.update(self._prepare_remake_audio())
        return inputs

    def run_warmup(self):
        if self.edit_mode not in ("swap", "removal"):
            return super().run_warmup()
        height, width = get_input_value(self.config, "size", (480, 480))
        self.input_info = self.prepare_request({"seed": 0, "return_result_tensor": True})
        try:
            if self.edit_mode == "swap":
                edge, content_size, output_size = self._swap_canvas(height, width, (height, width))
                count = get_input_value(self.config, "num_frames", 107)
                image = Image.new("RGB", (edge, edge))
                frames = np.broadcast_to(np.asarray(image), (count, edge, edge, 3))
                waveform = torch.zeros(2, round(count / FPS * self.audio_vae.sampling_rate))
                self.inputs = self._encode_swap_inputs(frames, image, waveform, content_size, output_size)
            else:
                anchor = Image.new("RGB", (width, height))
                frames = np.broadcast_to(np.asarray(anchor), (WINDOW_FRAMES + 1, height, width, 3))
                self.inputs = {"guide": frames, "anchor": anchor}
            self.run_main()
        finally:
            self.clear_warmup_state()

    def _prepare_remake_audio(self):
        request = self.input_info
        path = request.audio_path or request.video_path
        if not path:
            return {}

        duration = self.request_num_frames / FPS
        rate = self.audio_vae.sampling_rate
        samples = round(duration * rate)
        soundtrack = decode_reference_audio(path, max_duration=duration, optional_stream=not request.audio_path)
        if soundtrack is None:
            waveform = torch.zeros(2, samples)
        else:
            waveform = prepare_reference_waveform(*soundtrack, rate, duration)
            waveform = F.pad(waveform[:, :samples], (0, max(0, samples - waveform.shape[-1])))
        latent_samples = audio_latent_num_frames(self.request_num_frames) * self.audio_vae.hop_length
        aligned = F.pad(waveform, (0, latent_samples - samples))
        return {"soundtrack": waveform.unsqueeze(0), "target_audio_latents": self.audio_vae.encode(aligned)}

    def _prepare_swap_inputs(self):
        request = self.input_info
        if not request.video_path or not request.image_path:
            raise ValueError("BFS H3 requires a source video_path and an identity image_path")
        frames, fps, soundtrack = decode_reference_video(request.video_path, max_duration=(request.num_frames or MAX_GUIDE_FRAMES) / FPS)
        frames = resample_reference_frames(frames, fps)
        if request.num_frames is None:
            available = min(len(frames), MAX_GUIDE_FRAMES)
            count = (available - LATENTS_PER_CHUNK) // FRAMES_PER_CHUNK * FRAMES_PER_CHUNK + LATENTS_PER_CHUNK
        else:
            count = request.num_frames
            if count > len(frames):
                raise ValueError(f"BFS H3 requested {count} frames but the source has only {len(frames)} at {FPS} fps")
        edge, content_size, output_size = self._swap_canvas(*frames.shape[1:3], request.size)
        validate_t2av_geometry(count, edge, edge)
        frames = self._fit_swap_guide(frames[:count], edge, content_size)
        portrait = ImageOps.pad(load_rgb_image(request.image_path), (edge, edge), method=Image.Resampling.LANCZOS, color="black")
        sample_rate = self.audio_vae.sampling_rate
        samples = round(count / FPS * sample_rate)
        waveform = torch.zeros(2, samples)
        if soundtrack is not None:
            source = prepare_reference_waveform(*soundtrack, sample_rate, count / FPS)
            copied = min(samples, source.shape[-1])
            waveform[:, :copied] = source[:, :copied]
        return self._encode_swap_inputs(frames, portrait, waveform, content_size, output_size)

    def _encode_swap_inputs(self, frames, portrait, waveform, content_size, output_size):
        self.clear_conditioning_state()
        self.request_num_frames, self.request_height, self.request_width = frames.shape[:3]
        identity = MiniMaxH3PreparedReference("image", image=portrait)
        text = self.text_encoders[0].infer(self._swap_prompt(self.input_info.prompt), references=[identity])
        # Only the portrait is an identity reference in Qwen's presentation. The guide's
        # KV rows are placed directly on the target timeline by the scheduler.
        guide = MiniMaxH3PreparedReference("video", frames=frames)
        self.condition_video_latents, _ = self._encode_references([guide, identity])
        identity.image = None
        self.prepared_references = [identity]
        # The published workflow selects Empty Audio for its guide. The input soundtrack
        # is carried through to the exported edit independently of the denoising loop.
        samples = audio_latent_num_frames(self.request_num_frames) * self.audio_vae.hop_length
        self.condition_audio_latents = [self.audio_vae.encode(torch.zeros(2, samples))]
        return {"text_encoder_output": text, "soundtrack": waveform.unsqueeze(0), "content_size": content_size, "output_size": output_size}

    @staticmethod
    def _swap_prompt(details):
        return (
            "head_swap:\n\nsubject_definitions:\n<Subject 1> is the complete head identity from <Picture 1>, including facial structure, "
            f"head shape, hair, skin and distinctive features. {details or ''}\n"
            "<Subject 2> is the original person in <Video 1>, the guide for body motion, camera, environment and timing.\n\n"
            "summary:\n[video editing + reference generation] Replace only the entire head of <Subject 2> with the identity of <Subject 1>.\n\n"
            "retention_analysis:\n<Subject 1>: transfer the complete head identity throughout the clip. "
            "<Subject 2>: preserve body, neck, clothing, gestures and performance. <Video 1>: retain framing, lighting, timing and background.\n\n"
            "detailed_description:\nIntegrate the head from <Picture 1> naturally onto the moving body in <Video 1>, tracking the original "
            "head orientation, gaze, expression, speech and occlusions frame by frame. Preserve the scene and the rest of the body.\n\n"
            "overall_soundscape: Preserve the original soundtrack.\nnon_diegetic_music: As in the source."
        )

    @staticmethod
    def _even_scaled_size(height, width, scale):
        return max(2, round(height * scale / 2) * 2), max(2, round(width * scale / 2) * 2)

    @classmethod
    def _swap_canvas(cls, source_height, source_width, size):
        if size:
            height, width = size
            if min(height, width) < 2 or height % 2 or width % 2:
                raise ValueError("BFS H3 output size must contain positive even dimensions [height, width]")
        else:
            height, width = cls._even_scaled_size(source_height, source_width, min(1.0, 768 / max(source_height, source_width)))
        requested_edge = (max(height, width) + CANVAS_MULTIPLE - 1) // CANVAS_MULTIPLE * CANVAS_MULTIPLE
        max_edge = math.isqrt(MAX_PIXELS) // CANVAS_MULTIPLE * CANVAS_MULTIPLE
        edge = min(requested_edge, max_edge)
        if edge < requested_edge:
            logger.info("BFS H3 renders on a {}x{} canvas within H3's {} pixel budget and resizes the crop to {}x{}", edge, edge, MAX_PIXELS, width, height)
        content_height, content_width = cls._even_scaled_size(height, width, min(1.0, edge / max(height, width)))
        return edge, (content_height, content_width), (height, width)

    @classmethod
    def _fit_swap_guide(cls, frames, edge, content_size):
        content_height, content_width = content_size
        source_h, source_w = frames.shape[1:3]
        scale = min(content_height / source_h, content_width / source_w)
        height, width = cls._even_scaled_size(source_h, source_w, scale)
        resized = resize_resampling_frames(frames, height, width, device=AI_DEVICE)
        if height == width == edge:
            return resized
        top, left = (edge - height) // 2, (edge - width) // 2
        padded = np.zeros((len(frames), edge, edge, 3), dtype=np.uint8)
        padded[:, top : top + height, left : left + width] = resized
        return padded

    @staticmethod
    def _crop_swap_video(video, content_size, output_size):
        content_height, content_width = content_size
        top, left = (video.shape[-2] - content_height) // 2, (video.shape[-1] - content_width) // 2
        video = video[..., top : top + content_height, left : left + content_width]
        if video.shape[-2:] == output_size:
            return video
        # Decode returns [1,C,F,H,W]; bilinear interpolation only resizes space.
        frames = video[0].transpose(0, 1)
        return F.interpolate(frames, size=output_size, mode="bilinear", align_corners=False).transpose(0, 1).unsqueeze(0)

    def _prepare_removal_inputs(self):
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

    @staticmethod
    def _removal_windows(frame_count):
        """Yield (start, stop, first new frame); keep the final window full whenever possible."""
        start, written = 0, 0
        while written < frame_count:
            stop = min(start + WINDOW_FRAMES, frame_count)
            yield start, stop, written
            written = stop
            stride = WINDOW_FRAMES - 1
            start = max(stride, min(start + stride, frame_count - WINDOW_FRAMES))

    def _video_to_uint8_frames(self, video):
        return self.video_vae.rgb_to_uint8(video)[0].permute(1, 2, 3, 0).contiguous().cpu()

    def _encode_removal_window(self, guide, anchor, history):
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
        prompt = " ".join(filter(None, (self._REMOVAL_PROMPT, self.input_info.prompt)))
        text = self.text_encoders[0].infer(prompt, references=[image_ref, guide_ref])
        pixels = torch.from_numpy(guide.copy()).permute(3, 0, 1, 2).unsqueeze(0).float().div_(255)
        self.condition_video_latents.append(self.video_vae.encode_condition(pixels, video=True))
        return {"text_encoder_output": text}

    def _removal_history(self, start, video, audio):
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

    def decode_output_video(self, video_latents):
        if self.edit_mode == "remake":
            return super().decode_output_video(video_latents)
        # The other modes crop or join decoded frames before writing the final MP4.
        video = self.video_vae.decode(video_latents)
        if self.edit_mode == "swap" and video is not None:
            return self._crop_swap_video(video, self.inputs["content_size"], self.inputs["output_size"])
        return video

    def decode_output_audio(self, audio_rows):
        if "soundtrack" in self.inputs:
            return self.inputs["soundtrack"]
        return super().decode_output_audio(audio_rows)

    def _reference_windows(self, request, source):
        windows = source["windows"]
        history = None
        try:
            requests = iter_reference_requests(request, rate=self.audio_vae.sampling_rate, **source)
            for index, (window, current) in enumerate(zip(windows, requests)):
                logger.info(f"H3 {self.edit_mode} window {index + 1}/{len(windows)}: start={window.start}, frames={window.length}, trim={window.trim}, keep={window.keep}, size={current.size}")
                self.input_info = current
                self.inputs = super()._run_input_encoder_local_h3()
                self.inputs["soundtrack"] = current.video_path[0].waveform
                if history is not None:
                    self.condition_video_latents.append(history)
                video, _ = self.run_denoising_window()
                history = self.scheduler.video_tail() if index + 1 < len(windows) else None
                self.scheduler.clear()
                self.clear_conditioning_state()
                self.inputs = {}
                if video is not None:
                    yield video[:, :, window.trim : window.trim + window.keep]
                    del video
        finally:
            self.input_info = request

    def process_images_after_vae_decoder(self):
        if self.edit_mode not in REFERENCE_EDIT_MODES:
            return super().process_images_after_vae_decoder()

        request = self.input_info
        windows = self.inputs["windows"]
        rate = self.audio_vae.sampling_rate
        if request.return_result_tensor:
            result = None
            count = sum(window.keep for window in windows)
            offset = 0
            for chunk in self.gen_video:
                if result is None:
                    result = torch.empty(1, count, 3, *chunk.shape[-2:], dtype=chunk.dtype, device="cpu")
                result[:, offset : offset + chunk.shape[2]].copy_(chunk.transpose(1, 2))
                offset += chunk.shape[2]
            if result is not None:
                audio = self.gen_audio if self.gen_audio is not None else torch.zeros(2, round(count * rate / FPS))
                return {"video": result, "audio": audio.unsqueeze(0), "sampling_rate": rate}
        elif request.save_result_path and (not dist.is_initialized() or dist.get_rank() == 0):
            target = Path(request.save_result_path)
            if target.suffix.lower() != ".mp4":
                raise ValueError("MiniMax-H3 save_result_path must end in .mp4")
            target.parent.mkdir(parents=True, exist_ok=True)
            audio = Audio(waveform=self.gen_audio, sampling_rate=rate) if self.gen_audio is not None else None
            with TemporaryDirectory(dir=target.parent) as directory:
                output = Path(directory) / target.name
                encode_video(
                    video=(self._video_to_uint8_frames(chunk) for chunk in self.gen_video),
                    fps=FPS,
                    audio=audio,
                    output_path=str(output),
                    video_chunks_number=len(windows),
                    video_codec_options=self.config.get("video_codec_options"),
                )
                output.replace(target)
            logger.info(f"MiniMax-H3 output saved to {target}")
        else:
            # Non-writing ranks still participate in parallel denoising and VAE decode.
            for _ in self.gen_video:
                pass
        return {"video": None, "audio": None}

    def _generate_video_audio(self):
        if self.edit_mode in REFERENCE_EDIT_MODES:
            return self._reference_windows(self.input_info, self.inputs), self.inputs["soundtrack"]
        if self.edit_mode != "removal":
            return super()._generate_video_audio()

        guide, anchor = self.inputs["guide"], self.inputs["anchor"]
        seed = self.input_info.seed
        output_video = output_audio = None
        try:
            self._ensure_vae_loaded()
            rate = self.audio_vae.sampling_rate
            count, height, width = guide.shape[:3]
            if not self.video_vae.decode_parallel or dist.get_rank() == 0:
                output_video = torch.empty(1, 3, count, height, width, dtype=torch.float32)
                output_audio = torch.empty(1, 2, round(count * rate / FPS), dtype=torch.float32)
            for index, (start, stop, written) in enumerate(self._removal_windows(count)):
                history = self._removal_history(start, output_video, output_audio) if start else None
                window = guide[start:stop]
                if len(window) < WINDOW_FRAMES:
                    window = np.concatenate((window, np.repeat(window[-1:], WINDOW_FRAMES - len(window), axis=0)))
                self.input_info.seed = (seed + index) % (1 << 64)
                self.inputs = self._encode_removal_window(window, anchor, history)
                video, audio = self.run_denoising_window()
                if output_video is not None:
                    output_video[:, :, written:stop] = video[:, :, written - start : stop - start]
                    offset, left, right = (round(i * rate / FPS) for i in (start, written, stop))
                    output_audio[..., left:right] = audio[..., left - offset : right - offset]
            self.request_num_frames = count
            if output_audio is not None:
                output_audio.zero_()
            return output_video, output_audio
        finally:
            self.input_info.seed = seed
