import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from loguru import logger

from lightx2v.common.offload.module_adapter import temporary_device_weights
from lightx2v.models.audio_encoders.hf.minimax_h3_causal.driving import MiniMaxH3DrivingAudio, MiniMaxH3StreamingDrivingAudio
from lightx2v.models.audio_encoders.hf.minimax_h3_causal.streaming import MiniMaxH3StreamingAudioDecoder
from lightx2v.models.audio_encoders.hf.minimax_h3_causal.vae_graph import MiniMaxH3AudioDecoderGraph
from lightx2v.models.networks.minimax_h3.packing import AUDIO_LATENTS_PER_SECOND, FPS, FRAMES_PER_CHUNK, unpatchify_video_tokens, video_latent_num_frames
from lightx2v.models.networks.minimax_h3.packing_ref2av import MAX_REFERENCE_IMAGES, RESIZE_BANDS, MiniMaxH3PreparedReference
from lightx2v.models.networks.minimax_h3_causal.clean.model import MiniMaxH3CleanModel
from lightx2v.models.networks.minimax_h3_causal.clean.streaming import GLOBAL_KEY, REFERENCE_KEY, prompt_key
from lightx2v.models.runners.h3.autoregressive_runner import H3AutoregressiveRunnerMixin
from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
from lightx2v.models.runners.minimax_h3_causal.motion import prepare_motions
from lightx2v.models.runners.minimax_h3_causal.reference_cache import MiniMaxH3ReferenceCache
from lightx2v.models.schedulers.minimax_h3_causal.clean_scheduler import MiniMaxH3CleanScheduler
from lightx2v.models.video_encoders.hf.minimax_h3_causal.streaming import MiniMaxH3LiveVideoDecoder, MiniMaxH3StreamingVideoDecoder
from lightx2v.models.video_encoders.hf.minimax_h3_causal.vae_graph import MiniMaxH3VideoDecoderGraph
from lightx2v.utils.profiler import no_sync_profiling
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
        if config.get("cpu_offload") and config.get("offload_granularity") != "block":
            raise ValueError("Causal H3 DiT CPU offload requires offload_granularity='block'")
        unsupported = [
            key
            for key in (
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
        self.audio_decode_graph = None
        self.video_decode_graph = None
        super().__init__(config)
        # Both PIL and the reference cache consume CPU pixels. Keep their
        # transfer separate from the encoder's device collectives.
        self.input_group = dist.new_group(backend="gloo") if dist.is_initialized() and dist.get_world_size() > 1 else None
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
        self.vae_encoder_cpu_offload = self.config.get("vae_encoder_cpu_offload", False) and not video_vae.cpu_offload
        if self.vae_encoder_cpu_offload:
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

    def _vae_encoder_weights(self):
        vae = self.video_vae
        return temporary_device_weights(vae.encoder, vae.quant_conv, device=vae.execution_device, enabled=self.vae_encoder_cpu_offload)

    def _get_cached_conditioning(self, image_digests):
        if self.reference_cache is None:
            return None, None, None
        key, text, latents = self.reference_cache.get(self.prepared_references, prompt=self.input_info.prompt, image_digests=image_digests)
        refs_hit, text_hit = latents is not None, text is not None
        if self.input_group is not None:
            # All ranks must take the same encoding branches, including
            # after a cancelled/failed request left only some caches filled.
            flags = torch.tensor([refs_hit, text_hit], dtype=torch.int32, device=AI_DEVICE)
            dist.all_reduce(flags, op=dist.ReduceOp.MIN)
            refs_hit, text_hit = flags.tolist()
        if is_main_process():
            logger.info("H3 reference cache: references={}, global={}", "hit" if refs_hit else "miss", "hit" if text_hit else "miss")
        return key, text if text_hit else None, latents if refs_hit else None

    def _prepare_audio(self):
        info = self.input_info
        if self.generate_audio:
            audio_path = info.stream_config.get("reference_audio_path") if self.live_stream else info.audio_path
            if not audio_path:
                raise ValueError("RefA2AV live input requires stream_config.reference_audio_path for the voice reference")
            return self._prepare_reference_audio(audio_path)
        if self.live_stream:
            return None  # The live runner encodes incoming audio chunk by chunk.
        return MiniMaxH3DrivingAudio(
            self.audio_vae,
            info.audio_path,
            num_frames=self.request_num_frames,
            mono=self.config.get("audio_mono", False),
            loop=self.config.get("loop_audio", False),
        )

    def _start_images(self, pool, image_paths, check_upload):
        if not is_main_process():
            return None, None
        info = self.input_info
        upload = pool.submit(self.reference_cache.read_images, image_paths, info.prompt) if check_upload else None

        def prepare():
            sources = upload.result().sources if upload is not None else image_paths
            return self._prepare_references({"image": sources}, resize_pool=pool)

        return pool.submit(prepare), upload

    def _upload_hint(self, upload):
        # A failed read propagates through the image job with the other input errors.
        digests = None
        prefetch = [False, False]
        if upload is not None and upload.exception() is None:
            result = upload.result()
            digests = result.digests
            prefetch = [result.prefetch_vision, result.prefetch_vae]
        if self.input_group is not None:
            dist.broadcast_object_list(prefetch, src=0, group=self.input_group)
        return digests, *prefetch

    def _stage_inputs(self, vision, vae, *, input_jobs=None):
        """Stage weights on all ranks, collecting the CPU inputs only during prefetch."""
        group = self.input_group
        references = []
        error = None
        try:
            if vision is not None:
                vision.enter_context(self.text_encoders[0].vision_weights())
            if vae is not None:
                vae.enter_context(self._vae_encoder_weights())
            if input_jobs is not None:
                images, audio = input_jobs
                if images is not None:
                    references = images.result()
                prepared_audio = audio.result()
        except Exception as exc:
            if group is None:
                raise
            error = exc

        if group is not None:
            # All ranks must finish staging before the next pixel, TP or VAE collective.
            status = [None] * dist.get_world_size(group)
            sizes = [ref.image.size for ref in references]
            dist.all_gather_object(status, (str(error) if error is not None else None, sizes), group=group)
            for rank, (failure, _) in enumerate(status):
                if failure is not None:
                    raise RuntimeError(f"H3 input preparation failed on rank {rank}: {failure}") from error

        if input_jobs is None:
            return
        if group is not None:
            self._broadcast_images(references, status[0][1])
        if self.generate_audio:
            references.append(prepared_audio)
        else:
            self.driving_audio = prepared_audio
        self.prepared_references = references

    def _broadcast_images(self, references, sizes):
        main = is_main_process()
        for index, (width, height) in enumerate(sizes):
            if main:
                pixels = torch.from_numpy(np.array(references[index].image))
            else:
                pixels = torch.empty((height, width, 3), dtype=torch.uint8)
            dist.broadcast(pixels, src=0, group=self.input_group)
            if not main:
                references.append(MiniMaxH3PreparedReference("image", image=Image.fromarray(pixels.numpy())))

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
        if len(image_paths) > MAX_REFERENCE_IMAGES:
            raise ValueError(f"Causal H3 accepts at most {MAX_REFERENCE_IMAGES} reference images")
        encoder = self.text_encoders[0]
        check_upload = self.reference_cache is not None and (encoder.vision_cpu_offload or self.vae_encoder_cpu_offload)

        # Two input jobs can run alongside the resize workers. Keep TP on this thread.
        with ThreadPoolExecutor(max_workers=RESIZE_BANDS + 2) as pool, ExitStack() as vision_weights, ExitStack() as vae_weights:
            audio = pool.submit(self._prepare_audio)
            images, upload = self._start_images(pool, image_paths, check_upload)
            motion = encoder.infer(self.motion_by_chunk[0])
            digests, prefetch_vision, prefetch_vae = self._upload_hint(upload) if check_upload else (None, True, True)
            vision = vision_weights if encoder.vision_cpu_offload else None
            vae = vae_weights if self.vae_encoder_cpu_offload else None
            self._stage_inputs(vision if prefetch_vision else None, vae if prefetch_vae else None, input_jobs=(images, audio))

            key, text, latents = self._get_cached_conditioning(digests)
            encode_global = text is None
            # Unchanged uploads can still miss after cropping or audio clipping.
            missing_vision = vision if encode_global and not prefetch_vision else None
            missing_vae = vae if latents is None and not prefetch_vae else None
            if missing_vision is not None or missing_vae is not None:
                self._stage_inputs(missing_vision, missing_vae)

            if encode_global:
                text = encoder.infer(info.prompt, references=self.prepared_references, prefetched_vision=vision)
            if latents is None:
                latents = self._encode_references(self.prepared_references)
        if key is not None and encode_global:
            self.reference_cache.store(key, self.prepared_references, text, latents, prompt=info.prompt, image_digests=digests)
        self.condition_video_latents, self.condition_audio_latents = latents
        return {"text_encoder_output": text, "motion_text_output": motion}

    def _encode_reference_conditions(self, **encoder_kwargs):
        encoder = self.text_encoders[0]
        key, text, latents = self._get_cached_conditioning(None)
        update_cache = text is None or latents is None
        if text is None:
            text = encoder.infer(self.input_info.prompt, references=self.prepared_references, **encoder_kwargs)
        if latents is None:
            with self._vae_encoder_weights():
                latents = self._encode_references(self.prepared_references)
        if key is not None and update_cache:
            self.reference_cache.store(key, self.prepared_references, text, latents, prompt=self.input_info.prompt, image_digests=None)
        self.condition_video_latents, self.condition_audio_latents = latents
        return text

    def clear_conditioning_state(self):
        super().clear_conditioning_state()
        self.driving_audio = None
        self.motion_by_chunk = {}

    def get_stream_output_path(self, input_info):
        # This runner owns joint AV output, including generated audio.
        return None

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
        if not self.live_stream and self.config.get("video_streaming_encode", False):
            self.init_video_writer(super().get_stream_output_path(self.input_info))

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

    def _prompt_valid_duration(self, prompt=None):
        return FRAMES_PER_CHUNK / self.va_controller.record_fps if "<Audio 1>" in (prompt or self.motion_by_chunk[0]) else 0.0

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
        self.inputs["text_encoder_output"] = self._encode_reference_conditions(collect_garbage=False)
        return True

    def _switch_live_image(self, image_path, chunk_index, *, command_id, global_prompt=""):
        if not image_path and global_prompt.strip():
            if global_prompt != self.input_info.prompt:
                self.inputs["text_encoder_output"] = self.text_encoders[0].infer(global_prompt, references=self.prepared_references, collect_garbage=False)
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
        from lightx2v.server.ws.bilibili.config import is_bilibili_input

        media_inputs = self._prefill_live_conditions()
        self.set_vae_decode_tile_shape()
        origin_motion = (self.inputs["motion_text_output"], self.motion_by_chunk[0], "")
        valid_duration = self._prompt_valid_duration()
        speech_valid_durations = deque()
        text_input = self.generate_audio and self.input_info.audio_path.get("type") == "ws"
        indexed_controls = text_input or is_bilibili_input(getattr(self.input_info, "stream_config", None))
        restore_at = -1
        chunk_index = stream_start_idx = 0
        output_rank = self.va_controller.target_recorder_rank
        is_recorder_rank = self.va_controller.rank == output_rank

        if not self.generate_audio:
            self.driving_audio = MiniMaxH3StreamingDrivingAudio(self.audio_vae, mono=self.config.get("audio_mono", False))
        if is_recorder_rank and not self.reuse_input_audio:
            self._init_audio_decode_graph()

        with no_sync_profiling(self.video_decode_graph is not None), ExitStack() as decoders:
            decoder = MiniMaxH3LiveVideoDecoder(
                self.video_vae,
                output_uint8=True,
                pinned_memory=self.config.get("vae_rgb_pinned_memory", False),
                decode_graph=self.video_decode_graph,
                output_rank=output_rank,
                audio_vae=None if self.reuse_input_audio else self.audio_vae,
                audio_decode_graph=self.audio_decode_graph,
                input_sample_rate=self.va_controller.audio_sr,
                output_sample_rate=self.va_controller.record_audio_sr,
                record_fps=self.va_controller.record_fps,
                publish=self._publish_live_frames if is_recorder_rank else None,
            )
            decoders.callback(decoder.close)

            try:
                while True:
                    self.check_stop()
                    control = self.va_controller.next_control(chunk_index) if indexed_controls else self.va_controller.next_control()
                    local_index = chunk_index - stream_start_idx

                    if control.action == "switch_image":
                        if self._switch_live_image(control.data["image_path"], chunk_index, command_id=control.data["command_id"], global_prompt=control.data["global_prompt"]):
                            stream_start_idx = chunk_index
                            # Empty embeddings carry dtype/device only; recreate
                            # after global reference conditioning changes.
                            media_inputs = {"text_encoder_output": {"prompt_embeds": self.inputs["text_encoder_output"]["prompt_embeds"][:0]}}
                        continue

                    if control.action == "perform_action":
                        prompt, duration, command_id = control.data["prompt"], control.data["duration"], control.data["command_id"]
                        speech_valid_durations = deque(control.data.get("valid_durations", ()))
                        text = self.text_encoders[0].infer(prompt)
                        self._commit_live_motion(text, local_index, prompt=prompt, command_id=command_id)
                        valid_duration = self._prompt_valid_duration(prompt)
                        if duration == -1:
                            origin_motion = text, prompt, command_id
                        elif duration > 0 and control.data.get("superseded_prompt"):
                            origin_motion = None, control.data["superseded_prompt"], control.data["superseded_command_id"]
                        restore_at = chunk_index + math.ceil(duration * FPS / FRAMES_PER_CHUNK) if duration > 0 else -1
                        if is_main_process():
                            logger.info("H3 live motion switched at chunk {} for {}s | command_id={}", chunk_index, duration, command_id)
                        continue

                    # 换 motion prompt 时带 duration，到期后自动恢复之前的 motion prompt
                    if restore_at >= 0 and chunk_index >= restore_at:
                        text, prompt, origin_command_id = origin_motion
                        pending = text is None
                        if pending:
                            text = self.text_encoders[0].infer(prompt)
                            origin_motion = text, prompt, origin_command_id
                        self._commit_live_motion(text, local_index, prompt=prompt, command_id=origin_command_id)
                        valid_duration = self._prompt_valid_duration(prompt)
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
                    elif speech_valid_durations:
                        valid_duration = speech_valid_durations.popleft()

                    self.scheduler.cache.retain_history_for(local_index)
                    self._denoise_chunk(local_index, media_inputs, audio_latents=audio_latents)
                    spec = self.scheduler.plan.chunk_spec(local_index)
                    video = unpatchify_video_tokens(self.scheduler.video_latents, spec[1] - spec[0], self.scheduler.latent_height, self.scheduler.latent_width)
                    audio = waveform if self.reuse_input_audio else self.scheduler.audio_latents
                    decoder.submit_chunk(video, audio, chunk_index=chunk_index, valid_duration=valid_duration)

                    self.scheduler.prepare_chunk(local_index, clean=True)
                    self.model.infer(media_inputs)
                    decoder.collect_and_publish()
                    chunk_index += 1
            finally:
                # Decoders hold tensors used by the VAE streams.
                torch.cuda.synchronize()

    def run_vae_decoder(self, video, audio_rows):
        # Local work was drained by run_segment; rendezvous before saving.
        if dist.is_initialized():
            dist.barrier()
        return video, audio_rows

    def run_request(self, input_info):
        try:
            return super().run_request(input_info)
        finally:
            # run_main clears the request after inference; input encoding can
            # fail before entering that scope.
            if self.input_info is not None:
                self.end_run()

    def close(self):
        if self.input_group is not None:
            dist.destroy_process_group(self.input_group)
            self.input_group = None
        if self.audio_decode_graph is not None:
            self.audio_decode_graph.clear()
        if self.reference_cache is not None:
            self.reference_cache.clear()
        if self.video_decode_graph is not None:
            self.video_decode_graph.clear()
        super().close()
