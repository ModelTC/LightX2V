import numpy as np
import torch
from PIL import Image, ImageOps

from lightx2v.models.networks.minimax_h3.packing import FPS, FRAMES_PER_CHUNK, LATENTS_PER_CHUNK, audio_latent_num_frames, validate_t2av_geometry
from lightx2v.models.networks.minimax_h3.packing_ref2av import MiniMaxH3PreparedReference, decode_reference_video, prepare_reference_waveform, resample_reference_frames
from lightx2v.models.runners.minimax_h3.editing.head_swap_canvas import HeadSwapCanvas
from lightx2v.models.runners.minimax_h3.request_spec import MAX_GUIDE_FRAMES
from lightx2v.models.schedulers.minimax_h3.editing import H3HeadSwapScheduler
from lightx2v.utils.image_io import load_rgb_image
from lightx2v.utils.request_defaults import get_input_value


def head_swap_prompt(details):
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


class H3HeadSwapMixin:
    """Condition Ref2AV on a portrait and a motion guide aligned with the target."""

    supported_lora_modes = ("merge",)

    def init_scheduler(self):
        self.scheduler = H3HeadSwapScheduler(self.config)

    def _run_input_encoder_local_h3(self):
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
        canvas = HeadSwapCanvas.from_source(*frames.shape[1:3], request.size)
        validate_t2av_geometry(count, canvas.edge, canvas.edge)
        frames = canvas.fit_guide(frames[:count])
        portrait = ImageOps.pad(load_rgb_image(request.image_path), (canvas.edge, canvas.edge), method=Image.Resampling.LANCZOS, color="black")
        sample_rate = self.audio_vae.sampling_rate
        samples = round(count / FPS * sample_rate)
        waveform = torch.zeros(2, samples)
        if soundtrack is not None:
            source = prepare_reference_waveform(*soundtrack, sample_rate, count / FPS)
            copied = min(samples, source.shape[-1])
            waveform[:, :copied] = source[:, :copied]
        return self._encode_media(frames, portrait, waveform, canvas)

    def _encode_media(self, frames, portrait, waveform, canvas):
        self.clear_conditioning_state()
        self.request_num_frames, self.request_height, self.request_width = frames.shape[:3]
        identity = MiniMaxH3PreparedReference("image", image=portrait)
        text = self.text_encoders[0].infer(head_swap_prompt(self.input_info.prompt), references=[identity])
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
        return {"text_encoder_output": text, "soundtrack": waveform.unsqueeze(0), "canvas": canvas}

    def run_vae_decoder(self, video_rows, audio_rows):
        video, audio = super().run_vae_decoder(video_rows, audio_rows)
        return (self.inputs["canvas"].crop_output(video) if video is not None else None), audio

    def decode_output_audio(self, audio_rows):
        return self.inputs["soundtrack"]

    def run_warmup(self):
        height, width = get_input_value(self.config, "size", (480, 480))
        canvas = HeadSwapCanvas.from_source(height, width, (height, width))
        count = get_input_value(self.config, "num_frames", 107)
        self.input_info = self.prepare_request({"seed": 0, "return_result_tensor": True})
        image = Image.new("RGB", (canvas.edge, canvas.edge))
        frames = np.broadcast_to(np.asarray(image), (count, canvas.edge, canvas.edge, 3))
        waveform = torch.zeros(2, round(count / FPS * self.audio_vae.sampling_rate))
        try:
            self.inputs = self._encode_media(frames, image, waveform, canvas)
            self.run_main()
        finally:
            self.clear_warmup_state()
