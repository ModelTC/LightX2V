import math
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torchaudio
from loguru import logger

from lightx2v.models.audio_encoders.hf.minimax_h3_causal.driving import MiniMaxH3DrivingAudio, MiniMaxH3StreamingDrivingAudio
from lightx2v.models.audio_encoders.hf.minimax_h3_causal.streaming import MiniMaxH3StreamingAudioDecoder
from lightx2v.models.audio_encoders.hf.minimax_h3_causal.vae_graph import MiniMaxH3AudioDecoderGraph
from lightx2v.models.networks.minimax_h3.packing import AUDIO_LATENTS_PER_SECOND, FPS, FRAMES_PER_CHUNK, unpatchify_video_tokens, video_latent_num_frames
from lightx2v.models.networks.minimax_h3_causal.clean.model import MiniMaxH3CleanModel
from lightx2v.models.networks.minimax_h3_causal.clean.streaming import GLOBAL_KEY, REFERENCE_KEY, prompt_key
from lightx2v.models.runners.h3.autoregressive_runner import H3AutoregressiveRunnerMixin
from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
from lightx2v.models.runners.minimax_h3_causal.motion import prepare_motions
from lightx2v.models.runners.minimax_h3_causal.reference_cache import MiniMaxH3ReferenceCache
from lightx2v.models.schedulers.minimax_h3_causal.clean_scheduler import MiniMaxH3CleanScheduler
from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio
from lightx2v.models.video_encoders.hf.minimax_h3_causal.streaming import MiniMaxH3LiveVideoDecoder, MiniMaxH3StreamingVideoDecoder
from lightx2v.models.video_encoders.hf.minimax_h3_causal.vae_graph import MiniMaxH3VideoDecoderGraph
from lightx2v.models.video_encoders.hf.minimax_h3_causal.video_writer import MiniMaxH3StreamingVideoWriter
from lightx2v.utils.profiler import ProfilingContext4DebugL2, no_sync_profiling
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.request_defaults import get_input_value
from lightx2v.utils.utils import is_main_process
from lightx2v.utils.va_controller import VAController
from lightx2v_platform.base.global_var import AI_DEVICE


@RUNNER_REGISTER("minimax_h3_causal")
class MiniMaxH3CausalRunner(H3AutoregressiveRunnerMixin, MiniMaxH3Runner):
    """Shared v0.1 CleanAR loop; each instance serves one configured task.

    RefA2V supplies driving audio latents; RefA2AV denoises audio with video.
    Both use the same motion prefill, clean KV history and video output path.
    """

    supported_lora_modes = ("merge",)

    def __init__(self, config):
        if config["task"] not in ("refa2v", "refa2av"):
            raise ValueError("MiniMax-H3 causal requires task='refa2v' or 'refa2av'")
        self.generate_audio = config["task"] == "refa2av"
        self.reuse_input_audio = config.get("reuse_input_audio", False)
        unsupported = [
            key
            for key in (
                "cpu_offload",
                "video_vae_shared_cpu_weights",
                "warmup",
                "async_vae_decode",
            )
            if config.get(key, False)
        ]
        if unsupported:
            raise ValueError(f"Causal H3 does not support {unsupported}")
        if self.generate_audio and self.reuse_input_audio:
            raise ValueError("RefA2AV generates audio; reuse_input_audio is only supported by RefA2V")

        self.reference_cache = MiniMaxH3ReferenceCache() if config.get("reference_condition_cache", False) else None
        self.driving_audio = None
        self.video_writer = None
        self.audio_decode_graph = None
        self.video_decode_graph = None
        super().__init__(config)
        # Called on rank 0 with (RGB [1,3,F,H,W], start_frame, is_final).
        # With streaming encoding, RGB is borrowed until the callback returns.
        self.stream_callback = None
        self.va_controller = None

    @property
    def live_stream(self):
        return self.input_info is not None and isinstance(self.input_info.audio_path, dict)

    def load_model(self):
        if self.reference_cache is not None:
            self.reference_cache.clear()
        super().load_model()

    def load_transformer(self):
        return MiniMaxH3CleanModel(self.config["model_path"], self.config, self.init_device)

    def load_vae(self):
        video_vae, audio_vae = super().load_vae()
        video_vae.stitch_preallocate = self.config.get("vae_stitch_preallocate", False)
        if self.config.get("vae_decode_overlap", False):
            self.video_decode_graph = MiniMaxH3VideoDecoderGraph(video_vae)
            logger.info("MiniMax-H3 causal VAE: tile CUDA Graph + DiT overlap enabled")
        if self.config.get("vae_encoder_cpu_offload", False) and not video_vae.cpu_offload:
            video_vae.encoder.cpu()
            video_vae.quant_conv.cpu()
        # The decoder is unused when the output reuses the driving waveform.
        if self.reuse_input_audio and not audio_vae.cpu_offload:
            audio_vae.decoder.cpu()
            audio_vae.dec_in_proj.cpu()
        return video_vae, audio_vae

    def _init_audio_decode_graph(self):
        if self.audio_decode_graph is None and self.config.get("audio_vae_decode_overlap", False):
            self.audio_decode_graph = MiniMaxH3AudioDecoderGraph(self.audio_vae)
            logger.info("MiniMax-H3 causal: FP32 audio CUDA Graph + clean commit overlap enabled")

    def init_scheduler(self):
        self.scheduler = MiniMaxH3CleanScheduler(self.config)

    def _resolve_request_geometry(self, geometry_image=None):
        self.request_height, self.request_width = map(int, self.input_info.size or get_input_value(self.config, "size"))
        num_frames = self.input_info.num_frames
        self.request_num_frames = int(get_input_value(self.config, "num_frames") if num_frames is None else num_frames)
        if self.request_num_frames < 22 or min(self.request_height, self.request_width) <= 0 or self.request_height % 32 or self.request_width % 32:
            raise ValueError("Causal H3 requires at least 22 frames and positive canvas dimensions divisible by 32")
        self.input_info.size = [self.request_height, self.request_width]
        self.input_info.num_frames = self.request_num_frames

        video_latent_num_frames(self.request_num_frames)

    def _encode_references(self, references):
        if self.video_vae.cpu_offload or not self.config.get("vae_encoder_cpu_offload", False):
            return super()._encode_references(references)
        try:
            self.video_vae.encoder.to(self.video_vae.execution_device)
            self.video_vae.quant_conv.to(self.video_vae.execution_device)
            return super()._encode_references(references)
        finally:
            self.video_vae.encoder.cpu()
            self.video_vae.quant_conv.cpu()

    def _get_cached_conditioning(self):
        if self.reference_cache is None:
            return None, None
        cached = self.reference_cache.get(self.prepared_references, prompt=self.input_info.prompt)
        text, latents = cached if cached is not None else (None, None)
        hits = [latents is not None, text is not None]
        if dist.is_initialized():
            # All ranks must take the same encoding branches, including
            # after a cancelled/failed request left only some caches filled.
            flags = torch.tensor(hits, dtype=torch.int32, device=AI_DEVICE)
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)
            hits = flags.tolist()
        if not hits[0]:
            latents = None
        if not hits[1]:
            text = None
        if is_main_process():
            logger.info("H3 reference cache: references={}, global={}", "hit" if hits[0] else "miss", "hit" if hits[1] else "miss")
        return text, latents

    def _run_input_encoder_local_h3(self):
        self.clear_conditioning_state()
        self._resolve_request_geometry()
        info = self.input_info
        if not info.image_path or not info.audio_path or not info.prompt.strip():
            raise ValueError("Causal H3 requires image_path, audio_path, and a global prompt")
        motions = info.motions
        if self.live_stream and motions is None and (self.generate_audio or "idle_prompt" in info.stream_config):
            idle = info.stream_config.get("idle_prompt", "<Subject 1> waits quietly, keeps their mouth closed, and looks naturally at the camera. No speech.")
            motions = [{"frame": 0, "text": idle}]
        self.motion_by_chunk = prepare_motions(motions, prompt=info.prompt, num_frames=self.request_num_frames)
        image_paths = info.image_path if isinstance(info.image_path, (list, tuple)) else [info.image_path]
        reference_sources = {"image": image_paths}
        if self.generate_audio:
            audio_path = info.stream_config.get("reference_audio_path") if self.live_stream else info.audio_path
            if not audio_path:
                raise ValueError("RefA2AV live input requires stream_config.reference_audio_path for the voice reference")
            reference_sources["audio"] = [audio_path]
        self.prepared_references = self._prepare_references(reference_sources)
        if self.generate_audio and sum(reference.kind == "audio" for reference in self.prepared_references) != 1:
            raise ValueError("RefA2AV requires exactly one voice reference")
        text = self._encode_reference_conditions()
        # Motions are text-only conditions, independent of the reference cache.
        motion = self.text_encoders[0].infer(self.motion_by_chunk[0])
        if not self.generate_audio and not self.live_stream:
            self.driving_audio = MiniMaxH3DrivingAudio(
                self.audio_vae,
                info.audio_path,
                num_frames=self.request_num_frames,
                mono=self.config.get("audio_mono", False),
                loop=self.config.get("loop_audio", False),
            )
        return {"text_encoder_output": text, "motion_text_output": motion}

    def _encode_reference_conditions(self):
        encoder = self.text_encoders[0]
        text, latents = self._get_cached_conditioning()
        update_cache = text is None or latents is None
        if text is None:
            text = encoder.infer(self.input_info.prompt, references=self.prepared_references)
        if latents is None:
            latents = self._encode_references(self.prepared_references)
        if self.reference_cache is not None and update_cache:
            self.reference_cache.store(self.prepared_references, text, latents, prompt=self.input_info.prompt)
        self.condition_video_latents, self.condition_audio_latents = latents
        return text

    def clear_conditioning_state(self):
        super().clear_conditioning_state()
        self.driving_audio = None
        self.motion_by_chunk = {}

    def get_stream_output_path(self, input_info):
        # This runner owns joint AV output, including generated audio.
        return None

    def init_video_writer(self):
        if self.live_stream:
            return
        output_path = super().get_stream_output_path(self.input_info)
        if not output_path or not self.config.get("video_streaming_encode", False) or self.input_info.return_result_tensor:
            return
        if Path(output_path).suffix.lower() != ".mp4":
            raise ValueError("MiniMax-H3 AV output uses H.264/AAC; save_result_path must end in .mp4")
        if is_main_process():
            self.video_writer = MiniMaxH3StreamingVideoWriter(
                output_path,
                self.request_num_frames,
                int(self.config.get("fps", 24)),
                audio_sampling_rate=self.audio_vae.sampling_rate,
                pinned_memory=self.config.get("vae_rgb_pinned_memory", False),
                video_codec_options=self.config.get("video_codec_options"),
            )

    def init_run(self, stream_start_idx=0):
        text_blocks = [self.inputs["text_encoder_output"], self.inputs["motion_text_output"]]
        self.scheduler.prepare(
            seed=self.input_info.seed,
            num_frames=self.request_num_frames,
            height=self.request_height,
            width=self.request_width,
            text_token_tags=[block["text_token_tags"] for block in text_blocks],
            condition_video_latents=self.condition_video_latents,
            condition_audio_latents=self.condition_audio_latents,
            references=self.prepared_references,
            segment_starts=[0],
            live_stream=self.live_stream,
            stream_start_idx=stream_start_idx,
        )
        if is_main_process():
            logger.info(f"{self.config['task']}: {self.request_num_frames} frames, {self.scheduler.plan.num_chunks} DiT chunks, first motion encoded; later motions encode at chunk boundaries")
        self.init_video_writer()

    def prefill_clean_condition(self, entry_key, text):
        self.scheduler.prepare_condition(entry_key)
        self.model.infer({"text_encoder_output": text})

    def _denoise_chunk(self, index, media_inputs, *, audio_latents=None):
        scheduler = self.scheduler
        if not self.generate_audio and audio_latents is None:
            audio_latents = self.driving_audio.encode(scheduler.plan.chunk_slices(index)[1])
        scheduler.prepare_chunk(index, audio_latents=audio_latents)
        for step in range(scheduler.infer_steps):
            scheduler.step_pre(step)
            self.model.infer(media_inputs)
            scheduler.step_post()

    def run_segment(self, segment_idx=0):
        with no_sync_profiling(self.video_decode_graph is not None), ExitStack() as decoders:
            try:
                scheduler = self.scheduler
                global_text = self.inputs["text_encoder_output"]
                empty_text = {"prompt_embeds": global_text["prompt_embeds"][:0]}
                media_inputs = {"text_encoder_output": empty_text}
                self.prefill_clean_condition(GLOBAL_KEY, global_text)
                self.prefill_clean_condition(REFERENCE_KEY, empty_text)
                scheduler.cache.finalize_condition()
                video_decoder = MiniMaxH3StreamingVideoDecoder(
                    self.video_vae,
                    self.request_num_frames,
                    output_uint8=not self.input_info.return_result_tensor,
                    decode_graph=self.video_decode_graph,
                    output_writer=self.video_writer,
                )
                decoders.callback(video_decoder.close)
                main_rank = is_main_process()
                audio_decoder = None
                if main_rank and not self.reuse_input_audio:
                    self._init_audio_decode_graph()
                    audio_decoder = MiniMaxH3StreamingAudioDecoder(self.audio_vae, num_audio_latents=scheduler.num_audio_latents, decode_graph=self.audio_decode_graph)
                    decoders.callback(audio_decoder.close)
                video_outputs, audio_outputs = [], []
                emitted_frames = 0

                def emit_video(frames, *, final=False):
                    nonlocal emitted_frames
                    if not main_rank or frames is None:
                        return
                    if self.video_writer is None:
                        video_outputs.append(frames)
                    if self.stream_callback is not None:
                        self.stream_callback(frames, emitted_frames, final)
                    emitted_frames += frames.shape[2]

                if self.video_writer is not None:
                    self.video_writer.on_rgb_ready = lambda frames: emit_video(frames, final=emitted_frames + frames.shape[2] == self.request_num_frames)

                for index in range(scheduler.plan.num_chunks):
                    self.check_stop()
                    motion_text = self.inputs["motion_text_output"] if index == 0 else None
                    if index > 0 and index in self.motion_by_chunk:
                        motion_text = self.text_encoders[0].infer(self.motion_by_chunk[index])
                        scheduler.append_motion(index, motion_text["text_token_tags"])
                    scheduler.cache.retain_history_for(index)
                    if motion_text is not None:
                        self.prefill_clean_condition(prompt_key(scheduler.plan.segment_index(index)), motion_text)
                    self._denoise_chunk(index, media_inputs)
                    # Denoised latents are final. Both VAEs can run while DiT commits clean KV.
                    if audio_decoder is not None and self.audio_decode_graph is not None:
                        audio_decoder.submit(scheduler.audio_latents)
                    num_latent_frames = int(scheduler.plan.chunk_specs[index, 1] - scheduler.plan.chunk_specs[index, 0])
                    latents = unpatchify_video_tokens(scheduler.video_latents, num_latent_frames, scheduler.latent_height, scheduler.latent_width)
                    for frames in video_decoder.push(latents):
                        emit_video(frames)
                    if index + 1 < scheduler.plan.num_chunks:
                        scheduler.prepare_chunk(index, clean=True)
                        self.model.infer(media_inputs)
                    emit_video(video_decoder.flush())
                    if audio_decoder is not None:
                        ready_audio = audio_decoder.push(scheduler.audio_latents) if self.audio_decode_graph is None else audio_decoder.flush()
                        audio_outputs.extend(audio.cpu() for _, audio in ready_audio)
                    if main_rank:
                        logger.info(f"{self.config['task']} chunk {index + 1}/{scheduler.plan.num_chunks}")
                    if self.progress_callback:
                        self.progress_callback(100 * (index + 1) / scheduler.plan.num_chunks, 100)
                emit_video(video_decoder.finish(), final=True)
                if main_rank:
                    if audio_decoder is not None:
                        _, audio_tail = audio_decoder.finish()
                        audio_outputs.append(audio_tail.cpu())
                    video = torch.cat(video_outputs, dim=2) if self.video_writer is None else None
                    audio = self.driving_audio.waveform.unsqueeze(0) if self.reuse_input_audio else torch.cat(audio_outputs, dim=-1)
                    return video, audio
                return None, None
            finally:
                # Drain all request streams before ExitStack releases decoder tensors.
                torch.cuda.synchronize()

    def _prefill_live_conditions(self):
        text = self.inputs["text_encoder_output"]
        empty = {"prompt_embeds": text["prompt_embeds"][:0]}
        self.prefill_clean_condition(GLOBAL_KEY, text)
        self.prefill_clean_condition(REFERENCE_KEY, empty)
        self.scheduler.cache.finalize_condition()
        self.prefill_clean_condition(prompt_key(0), self.inputs["motion_text_output"])
        return {"text_encoder_output": empty}

    def _commit_live_motion(self, text, local_index, *, prompt, command_id):
        self.scheduler.append_motion(local_index, text["text_token_tags"])
        self.scheduler.cache.retain_history_for(local_index)
        self.inputs["motion_text_output"] = text
        self.prefill_clean_condition(prompt_key(self.scheduler.plan.segment_index(local_index)), text)
        recorder = self.va_controller.recorder
        if self.va_controller.ws_output is not None and recorder is not None:
            recorder.emit_prompt_update(prompt, command_id=command_id)

    def _update_live_image_condition(self, image_path, command_id, global_prompt):
        # Validate on every rank before any reference encoder enters collectives.
        references, error = None, ""
        try:
            references = self._prepare_references({"image": [image_path]})
            references.extend(ref for ref in self.prepared_references if ref.kind == "audio")
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        ready = torch.tensor([not error], dtype=torch.int32, device=AI_DEVICE)
        if dist.is_initialized():
            dist.all_reduce(ready, op=dist.ReduceOp.MIN)
        recorder = self.va_controller.recorder
        if not ready.item():
            error = error or "Reference image is unavailable on another rank"
            logger.warning("H3 reference image switch rejected | command_id={} | {}", command_id, error)
            if self.va_controller.ws_output is not None and recorder is not None:
                recorder.emit_error("set_image_failed", "Reference image update failed", command_id=command_id)
            return False
        self.input_info.image_path = image_path
        if global_prompt.strip():
            self.input_info.prompt = global_prompt
        self.prepared_references = references
        self.inputs["text_encoder_output"] = self._encode_reference_conditions()
        return True

    def _switch_live_image(self, image_path, chunk_index, *, command_id, global_prompt=""):
        if not image_path and global_prompt.strip():
            if global_prompt != self.input_info.prompt:
                self.inputs["text_encoder_output"] = self.text_encoders[0].infer(global_prompt, references=self.prepared_references)
                self.input_info.prompt = global_prompt
        elif not self._update_live_image_condition(image_path, command_id, global_prompt):
            return False

        self.model.reset_autoregressive_state()
        # Only conditioning/KV restart. Motion, audio VAE context, video history
        # and absolute action deadlines remain on the original live timeline.
        self.init_run(stream_start_idx=chunk_index)
        self._prefill_live_conditions()
        if is_main_process():
            change = "reference image" if image_path else "global prompt"
            logger.info("H3 {} switched at live chunk {} | command_id={} | global_prompt={}", change, chunk_index, command_id, self.input_info.prompt)
        recorder = self.va_controller.recorder
        if self.va_controller.ws_output is not None and recorder is not None:
            message = "Reference image updated" if image_path else "Global prompt updated"
            recorder.emit_image_update(command_id=command_id, message=message)
        return True

    def _resample_live_audio(self, audio, *, sample_rate=None):
        audio = torch.as_tensor(audio, dtype=torch.float32).reshape(-1, audio.shape[-1]).mean(dim=0)
        source_rate = self.audio_vae.sampling_rate if sample_rate is None else sample_rate
        target_rate = self.va_controller.record_audio_sr
        if source_rate != target_rate:
            audio = torchaudio.functional.resample(audio, source_rate, target_rate)
        return audio.cpu().contiguous().numpy()

    def _publish_live_frames(self, chunk_index, frames, audio, valid_duration):
        if self.va_controller.recorder is None:
            return
        video = frames[0].permute(1, 2, 3, 0).contiguous().cpu()
        tags = torch.full((1, 1, video.shape[0]), chunk_index, dtype=torch.int64, device=AI_DEVICE)
        self.va_controller.pub_livestream(video, torch.as_tensor(audio, dtype=torch.float32), tags, valid_duration=valid_duration)

    def run_main(self):
        if not self.live_stream:
            return super().run_main()
        try:
            self.init_run()
            self.va_controller = VAController(self)
            self.va_controller.start()
            self.va_controller.before_control()
            self._run_live()
        finally:
            try:
                self.end_run()
            finally:
                if self.va_controller is not None:
                    self.va_controller.clear()
                    self.va_controller = None

    def _run_live(self):
        media_inputs = self._prefill_live_conditions()
        self.set_vae_decode_tile_shape()
        origin_motion = (self.inputs["motion_text_output"], self.motion_by_chunk[0], "")
        active_prompt = None
        speech_valid_durations = deque()
        text_input = self.generate_audio and self.input_info.audio_path.get("type") == "ws"
        restore_at = -1
        chunk_index = stream_start_idx = 0
        output_rank = self.va_controller.target_recorder_rank
        is_recorder_rank = self.va_controller.rank == output_rank
        # VAE audio and video have different lookahead. Publish only paired
        # samples/frames, preserving both decoder states across image switches.
        pending_video = deque()
        pending_valid_duration = deque()
        audio_buffer = np.empty(0, dtype=np.float32)
        if not self.generate_audio:
            self.driving_audio = MiniMaxH3StreamingDrivingAudio(self.audio_vae, mono=self.config.get("audio_mono", False))
        emitted_chunk = 0
        with ExitStack() as decoders:
            video_decoder = MiniMaxH3LiveVideoDecoder(
                self.video_vae,
                output_uint8=True,
                pinned_memory=self.config.get("vae_rgb_pinned_memory", False),
                decode_graph=self.video_decode_graph,
                output_rank=output_rank,
            )
            decoders.callback(video_decoder.close)
            audio_decoder = None
            if is_recorder_rank and not self.reuse_input_audio:
                self._init_audio_decode_graph()
                audio_decoder = MiniMaxH3StreamingAudioDecoder(
                    self.audio_vae,
                    num_audio_latents=None,
                    decode_graph=self.audio_decode_graph,
                    low_latency=self.generate_audio and self.config.get("live_audio_decode_low_latency", False),
                )
                decoders.callback(audio_decoder.close)
            try:
                while True:
                    self.check_stop()
                    control = self.va_controller.next_control(chunk_index) if text_input else self.va_controller.next_control()
                    local_index = chunk_index - stream_start_idx

                    if control.action == "switch_image":
                        if self._switch_live_image(control.data["image_path"], chunk_index, command_id=control.data["command_id"], global_prompt=control.data["global_prompt"]):
                            stream_start_idx = chunk_index
                            # Empty embeddings carry dtype/device only; recreate
                            # after global reference conditioning changes.
                            media_inputs = {"text_encoder_output": {"prompt_embeds": self.inputs["text_encoder_output"]["prompt_embeds"][:0]}}
                        continue

                    if control.action == "perform_action":
                        prompt, command_id = control.data["prompt"], control.data["command_id"]
                        speech_valid_durations = deque(control.data.get("valid_durations", ()))
                        if speech_valid_durations:
                            duration_chunks = control.data["duration_chunks"]
                            duration = duration_chunks * FRAMES_PER_CHUNK / FPS
                        else:
                            duration = control.data["duration"]
                            duration_chunks = max(1, math.ceil(duration * FPS / FRAMES_PER_CHUNK)) if duration > 0 else 0
                        text = self.text_encoders[0].infer(prompt)
                        self._commit_live_motion(text, local_index, prompt=prompt, command_id=command_id)
                        active_prompt = prompt
                        if duration == -1:
                            origin_motion = text, prompt, command_id
                        elif duration > 0 and control.data.get("superseded_prompt"):
                            origin_motion = None, control.data["superseded_prompt"], control.data["superseded_command_id"]
                        restore_at = chunk_index + duration_chunks if duration_chunks else -1
                        if is_main_process():
                            logger.info("H3 live motion switched at chunk {} for {}s | command_id={}", chunk_index, duration, command_id)
                        continue

                    if restore_at >= 0 and chunk_index >= restore_at:
                        text, prompt, origin_command_id = origin_motion
                        pending = text is None
                        if pending:
                            text = self.text_encoders[0].infer(prompt)
                            origin_motion = text, prompt, origin_command_id
                        self._commit_live_motion(text, local_index, prompt=prompt, command_id=origin_command_id)
                        active_prompt = prompt
                        speech_valid_durations.clear()
                        restore_at = -1

                    if control.action == "wait":
                        time.sleep(0.01)
                        continue

                    audio_latents = None
                    if not self.generate_audio:
                        audio_slice = self.scheduler.plan.chunk_slices(local_index)[1]
                        duration = (audio_slice.stop - audio_slice.start) / AUDIO_LATENTS_PER_SECOND
                        waveform, valid_duration = self.va_controller.reader.get_audio_segment(duration)
                        if waveform is None:
                            time.sleep(0.01)
                            continue
                        audio_latents = self.driving_audio.encode(audio_slice, waveform, sample_rate=self.va_controller.audio_sr)
                        if is_recorder_rank and self.reuse_input_audio:
                            audio_buffer = np.concatenate((audio_buffer, self._resample_live_audio(waveform, sample_rate=self.va_controller.audio_sr)))

                    self.scheduler.cache.retain_history_for(local_index)
                    self._denoise_chunk(local_index, media_inputs, audio_latents=audio_latents)
                    if audio_decoder is not None and self.audio_decode_graph is not None:
                        audio_decoder.submit(self.scheduler.audio_latents)
                    self.scheduler.prepare_chunk(local_index, clean=True)
                    self.model.infer(media_inputs)
                    spec = self.scheduler.plan.chunk_spec(local_index)
                    video = unpatchify_video_tokens(self.scheduler.video_latents, spec[1] - spec[0], self.scheduler.latent_height, self.scheduler.latent_width)
                    if is_recorder_rank:
                        if speech_valid_durations:
                            valid_duration = speech_valid_durations.popleft()
                        elif self.generate_audio:
                            valid_duration = FRAMES_PER_CHUNK / self.va_controller.record_fps if "<Audio 1>" in (active_prompt or self.motion_by_chunk[0]) else 0.0
                        pending_valid_duration.append(valid_duration)
                    frames = video_decoder.push(video)
                    if is_recorder_rank:
                        if audio_decoder is not None:
                            outputs = audio_decoder.push(self.scheduler.audio_latents) if self.audio_decode_graph is None else audio_decoder.flush()
                            for _, waveform in outputs:
                                audio_buffer = np.concatenate((audio_buffer, self._resample_live_audio(waveform)))
                        # VAE lookahead can delay output across motion switches.
                        # Keep the source duration with its original chunk; do
                        # not recalculate RefA2V validity when RGB becomes ready.
                        pending_video.extend((frame, pending_valid_duration.popleft()) for frame in frames)
                        while pending_video:
                            frame, valid_duration = pending_video[0]
                            samples = round(frame.shape[2] * self.va_controller.record_audio_sr / self.va_controller.record_fps)
                            if audio_buffer.size < samples:
                                break
                            pending_video.popleft()
                            self._publish_live_frames(emitted_chunk, frame, audio_buffer[:samples], valid_duration)
                            audio_buffer = audio_buffer[samples:]
                            emitted_chunk += 1
                    chunk_index += 1
            finally:
                # Decoders hold tensors used by the VAE streams.
                torch.cuda.synchronize()

    def run_vae_decoder(self, video, audio_rows):
        # Local work was drained by run_segment; rendezvous before saving.
        if dist.is_initialized():
            dist.barrier()
        return video, audio_rows

    def process_images_after_vae_decoder(self):
        if not is_main_process():
            return {"video": None, "audio": None}
        if self.video_writer is None:
            return super().process_images_after_vae_decoder()
        audio = Audio(waveform=self.gen_audio[0].float().cpu(), sampling_rate=self.audio_vae.sampling_rate)
        # Only residual encoding remains here; earlier chunks overlapped DiT.
        with ProfilingContext4DebugL2("Finish Audio-Video Output"):
            self.video_writer.finish(audio=audio)
        logger.info("Video saved to {}", self.video_writer.output_path)
        return {"video": None, "audio": None}

    def run_request(self, input_info):
        try:
            return super().run_request(input_info)
        finally:
            # run_main clears the request after inference; input encoding can
            # fail before entering that scope.
            if self.input_info is not None:
                self.end_run()

    def end_run(self):
        try:
            if self.video_writer is not None:
                self.video_writer.close()
        finally:
            self.video_writer = None
            super().end_run()

    def close(self):
        if self.audio_decode_graph is not None:
            self.audio_decode_graph.clear()
        if self.reference_cache is not None:
            self.reference_cache.clear()
        if self.video_decode_graph is not None:
            self.video_decode_graph.clear()
        super().close()
