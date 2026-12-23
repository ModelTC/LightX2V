"""Motion transfer and character replacement with a shared Ref2AV timeline."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from loguru import logger

from lightx2v.models.networks.minimax_h3.packing import FPS
from lightx2v.models.runners.minimax_h3.edit.reference import iter_reference_requests, prepare_reference_edit
from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
from lightx2v.models.schedulers.minimax_h3.edit.scheduler import H3ReferenceEditScheduler
from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio
from lightx2v.utils.ltx2_media_io import encode_video
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.utils import is_main_process


@RUNNER_REGISTER("minimax_h3_animate")
@RUNNER_REGISTER("minimax_h3_replace")
class MiniMaxH3ReferenceEditRunner(MiniMaxH3Runner):
    supported_lora_modes = ("merge",)

    def prepare_request(self, request_data):
        request = super().prepare_request(request_data)
        if len(request.video_path or ()) != 1 or not request.image_path:
            raise ValueError("Provide one driving video and at least one reference image")
        return request

    def init_scheduler(self):
        self.scheduler = H3ReferenceEditScheduler(self.config)

    def _run_input_encoder_local_h3(self):
        if not self.input_info.video_path:
            # The base runner warms up Ref2AV with a synthetic image only.
            return super()._run_input_encoder_local_h3()
        self._ensure_vae_loaded()
        return prepare_reference_edit(self.input_info, self.audio_vae.sampling_rate)

    def decode_output_audio(self, audio_rows):
        # The original soundtrack is muxed once, after all video windows.
        return None

    def _reference_windows(self, request, source):
        windows = source["windows"]
        history = None
        try:
            requests = iter_reference_requests(request, rate=self.audio_vae.sampling_rate, **source)
            for index, (window, current) in enumerate(zip(windows, requests)):
                logger.info(f"{self.config['model_cls']} window {index + 1}/{len(windows)}: start={window.start}, frames={window.length}, trim={window.trim}, keep={window.keep}, size={current.size}")
                self.input_info = current
                self.inputs = super()._run_input_encoder_local_h3()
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

    def _run_generation(self):
        request = self.input_info
        windows = self.inputs["windows"]
        soundtrack = self.inputs["soundtrack"]
        rate = self.audio_vae.sampling_rate
        with closing(self._reference_windows(request, self.inputs)) as chunks:
            if request.return_result_tensor:
                result = None
                count = sum(window.keep for window in windows)
                offset = 0
                for chunk in chunks:
                    if result is None:
                        result = torch.empty(1, count, 3, *chunk.shape[-2:], dtype=chunk.dtype, device="cpu")
                    result[:, offset : offset + chunk.shape[2]].copy_(chunk.transpose(1, 2))
                    offset += chunk.shape[2]
                if result is not None:
                    audio = soundtrack if soundtrack is not None else torch.zeros(2, round(count * rate / FPS))
                    return {"video": result, "audio": audio.unsqueeze(0), "sampling_rate": rate}
            elif request.save_result_path and is_main_process():
                target = Path(request.save_result_path)
                if target.suffix.lower() != ".mp4":
                    raise ValueError("MiniMax-H3 save_result_path must end in .mp4")
                target.parent.mkdir(parents=True, exist_ok=True)
                audio = Audio(waveform=soundtrack, sampling_rate=rate) if soundtrack is not None else None
                with TemporaryDirectory(dir=target.parent) as directory:
                    output = Path(directory) / target.name
                    encode_video(
                        video=(self.video_vae.rgb_to_uint8(chunk)[0].permute(1, 2, 3, 0).contiguous().cpu() for chunk in chunks),
                        fps=FPS,
                        audio=audio,
                        output_path=str(output),
                        video_chunks_number=len(windows),
                        video_codec_options=self.config.get("video_codec_options"),
                    )
                    output.replace(target)
                logger.info("MiniMax-H3 output saved to {}", target)
            else:
                # Non-writing ranks still participate in parallel denoising and VAE decode.
                for _ in chunks:
                    pass
        return {"video": None, "audio": None}
