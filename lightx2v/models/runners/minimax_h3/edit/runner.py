"""Reference-guided edits on a shared Ref2AV timeline."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from loguru import logger

from lightx2v.models.networks.minimax_h3.packing import FPS
from lightx2v.models.runners.minimax_h3.edit.prompt import validate_reference_roles
from lightx2v.models.runners.minimax_h3.edit.reference import iter_reference_requests, prepare_reference_edit
from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
from lightx2v.models.schedulers.minimax_h3.edit.scheduler import H3ReferenceEditScheduler
from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio
from lightx2v.utils.ltx2_media_io import encode_video
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.utils import is_main_process


def restore_unedited_frames(video, frames, offset, edit_range):
    """Copy the normalized driver outside the global edit interval before encoding."""
    start, end = edit_range
    source = torch.from_numpy(frames).permute(3, 0, 1, 2)
    for region in (slice(0, max(0, start - offset)), slice(max(0, end - offset), None)):
        target = video[0, :, region]
        if target.numel():
            target.copy_(source[:, region])
            if target.dtype != torch.uint8:
                target.div_(255)


@RUNNER_REGISTER("minimax_h3_animate")
@RUNNER_REGISTER("minimax_h3_replace")
@RUNNER_REGISTER("minimax_h3_subject_replace")
@RUNNER_REGISTER("minimax_h3_remake")
class MiniMaxH3ReferenceEditRunner(MiniMaxH3Runner):
    supported_lora_modes = ("merge",)

    def prepare_request(self, request_data):
        request = super().prepare_request(request_data)
        if len(request.video_path or ()) != 1 or not request.image_path:
            raise ValueError("Provide one driving video and at least one reference image")
        if self.config["model_cls"] in ("minimax_h3_subject_replace", "minimax_h3_remake"):
            validate_reference_roles(request)
        if getattr(request, "edit_range", None) and request.guide_scale != 1:
            raise ValueError("edit_range requires guide_scale=1 for exact source restoration")
        if not 0 < getattr(request, "guide_scale", 1.0) <= 1:
            raise ValueError("guide_scale must be greater than zero and at most one")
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
        edit_range = getattr(request, "edit_range", None)
        history = None
        try:
            requests = iter_reference_requests(request, rate=self.audio_vae.sampling_rate, model_cls=self.config["model_cls"], **source)
            for index, (window, current) in enumerate(zip(windows, requests)):
                logger.info(f"{self.config['model_cls']} window {index + 1}/{len(windows)}: start={window.start}, frames={window.length}, trim={window.trim}, keep={window.keep}, size={current.size}")
                if edit_range and (window.output_start >= edit_range[1] or window.output_end <= edit_range[0]):
                    history = None
                    if is_main_process():
                        frames = current.video_path[0].frames[window.trim : window.trim + window.keep]
                        yield torch.from_numpy(frames).permute(3, 0, 1, 2).unsqueeze(0)
                        del frames
                    continue
                self.input_info = current
                self.inputs = super()._run_input_encoder_local_h3()
                if history is not None:
                    self.condition_video_latents.append(history)
                video, _ = self.run_denoising_window()
                # Never condition a continuation on frames that will be restored from the source.
                next_window = windows[index + 1] if index + 1 < len(windows) else None
                use_tail = next_window and (not edit_range or (edit_range[0] <= next_window.start and next_window.output_start < edit_range[1]))
                history = self.scheduler.video_tail() if use_tail else None
                self.scheduler.clear()
                self.clear_conditioning_state()
                self.inputs = {}
                if video is not None:
                    if edit_range:
                        restore_unedited_frames(video, current.video_path[0].frames, window.start, edit_range)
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
                    if chunk.dtype == torch.uint8:
                        chunk = chunk.float().div_(255)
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
