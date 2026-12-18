import time
from concurrent.futures import ThreadPoolExecutor

import torch
from loguru import logger

from lightx2v.models.input_encoders.hf.edenlive.proxy_dino import ProxyDINO
from lightx2v.models.input_encoders.hf.edenlive.recording import RecordingReader, frame_prompts, prepare_cover, prepare_recording
from lightx2v.models.networks.wan.edenlive_model import EdenLiveARModel, EdenLiveModel
from lightx2v.models.runners.autoregressive_runner import AutoregressiveRunnerMixin
from lightx2v.models.runners.lifecycle import RunnerLifecycleMixin
from lightx2v.models.runners.wan.streaming_vae import WanStreamingVAERunnerMixin
from lightx2v.models.runners.wan.wan_runner import Wan22DenseRunner, WanRunner
from lightx2v.models.schedulers.wan.edenlive.scheduler import EdenLiveARScheduler, EdenLiveScheduler
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.request_defaults import get_input_value
from lightx2v.utils.va_controller import VAController
from lightx2v_platform.base.global_var import AI_DEVICE


class EdenLiveRunner(RunnerLifecycleMixin):
    """Combine EdenLive inference with the Wan component loaders in concrete runners."""

    supported_lora_modes = ("merge",)

    model_class = EdenLiveModel
    scheduler_class = EdenLiveScheduler
    _WARMUP_TASKS = ("v2v",)
    _WARMUP_SHAPES = ((480, 480), (480, 832))
    # Warmup also includes the configured request shape.
    _WARMUP_PROMPTS = (
        "A person walks outdoors.",
        "A person in a light jacket walks along a garden path, turns their head toward a flowering tree, and briefly smiles at the camera.",
        "A person walks through a courtyard in the morning, looking toward the camera before turning to follow a path under an arch. Their jacket moves slightly in the breeze, soft shadows shift across the stones, and the camera follows at a steady pace without changing the framing.",
    )

    def __init__(self, config):
        config.setdefault("proxy_resize_mode", "bilinear")
        config.setdefault("proxy_condition_rmsnorm", False)
        config.setdefault("proxy_unconditional_control", "same")
        super().__init__(config)
        self.is_wan21 = config["model_cls"] in ["wan21_edenlive", "wan21_edenlive_ar"]
        self.chunk_callback = None
        self.recording_reader = None

    def prepare_request(self, request_data):
        input_info = super().prepare_request(request_data)
        if not input_info.video_path:
            raise ValueError("EdenLive v2v requires video_path")
        if not input_info.image_path:
            raise ValueError("EdenLive v2v requires an independent cover image_path")
        return input_info

    def run_pipeline(self, input_info):
        # Keep only the current request's output. The caller may still own its
        # previous result, but the runner must not retain it during input encode
        # or while the next full video is being assembled.
        self.gen_video = None
        self.gen_video_final = None
        try:
            return super().run_pipeline(input_info)
        finally:
            self.reset_model_request_state()
            if self.recording_reader is not None:
                self.recording_reader.close()
                self.recording_reader = None

    def init_scheduler(self):
        self.scheduler = self.scheduler_class(self.config)

    def load_transformer(self):
        return self.model_class(self.config["model_path"], self.config, self.init_device)

    def load_model(self):
        super().load_model()
        self.proxy_encoder = self.load_proxy_encoder()

    def load_proxy_encoder(self):
        return ProxyDINO(
            self.config["model_path"],
            self.config["proxy_resize_mode"],
            use_cuda_graph=self.config.get("use_cuda_graph", False),
            attention_type="torch_sdpa",
            quantized_ckpt=self.config.get("proxy_quantized_ckpt"),
            quant_scheme=self.config.get("proxy_quant_scheme"),
            fp8_activation_qmax=self.config.get("proxy_fp8_activation_qmax", 7.0),
        )

    def load_vae(self):
        if self.is_wan21 or not self.config.get("use_lightvae", False):
            return super().load_vae()
        self.vae_encoder = self._configure_vae_compile(self.load_vae_encoder(), components=("encoder",))
        return self.vae_encoder, self.load_vae_decoder()

    def load_vae_decoder(self):
        if self.is_wan21 or not self.config.get("use_lightvae", False):
            return super().load_vae_decoder()
        return WanStreamingVAERunnerMixin.load_vae_decoder(self)

    def encode_image_condition(self, image, frames):
        if not self.is_wan21:
            return {"vae_encoder_out": None, "clip_encoder_out": None}
        height, width = image.shape[-2:]
        pixels = image.new_zeros(1, 3, frames, height, width)
        pixels[0, :, 0] = image
        image_latent = self.vae_encoder.encode(pixels.to(GET_DTYPE()))
        image_latent = image_latent[0] if image_latent.ndim == 5 else image_latent
        mask = image_latent.new_zeros(4, *image_latent.shape[1:])
        mask[:, 0] = 1
        return {"vae_encoder_out": torch.cat((mask, image_latent)), "clip_encoder_out": self.run_image_encoder(image[None])}

    def prompt_schedule(self, chunk_size=1):
        prompt_travel = self.config.get("prompt_travel")
        if prompt_travel is None:
            return [self.input_info.prompt]
        if self.config["model_cls"] == "wan21_edenlive":
            raise ValueError("Wan2.1 bidirectional EdenLive does not support prompt_travel")
        logger.info("Prompt travel enabled: start_frames={}", prompt_travel["prompt_travel_start_frames"])
        return frame_prompts(prompt_travel, self.input_info.latent_shape[1], chunk_size, self.config["vae_stride"][0])

    def run_input_encoder(self):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.vae_encoder, self.vae_decoder = self.load_vae()
            self.image_encoder = self.load_image_encoder()
            self.proxy_encoder = self.load_proxy_encoder()
        height, width = self.get_target_size()
        fps = self.config["fps"]
        proxy, image, frames, prompt_embeddings = self._load_input_assets(height, width, fps)
        self.input_info.num_frames = frames
        self.input_info.latent_shape = self.get_latent_shape_with_target_hw()
        self.proxy_pixels = proxy
        return self._encode_inputs(image, frames, prompt_embeddings)

    def _load_input_assets(self, height, width, fps):
        return (*self.load_recording(height, width, fps), None)

    def load_recording(self, height, width, fps):
        return prepare_recording(self.input_info.video_path, self.input_info.image_path, height, width, fps, self.input_info.num_frames)

    def _initial_prompt_texts(self):
        return list(dict.fromkeys(self.prompts))

    def _encode_inputs(self, image, frames, prompt_embeddings=None, *, prompts=None):
        image = image.to(device=AI_DEVICE)
        clean = self.vae_encoder.encode(image[None, :, None].to(GET_DTYPE()))
        clean = clean[0] if clean.ndim == 5 else clean
        image_condition = self.encode_image_condition(image, frames)
        image_condition["clean_first_frame"] = clean
        self.prompt_embeddings = {} if prompt_embeddings is None else dict(prompt_embeddings)
        self.prompts = self.prompt_schedule() if prompts is None else prompts
        unique_prompts = [text for text in self._initial_prompt_texts() if text not in self.prompt_embeddings]
        batch_prompts = len(unique_prompts) > 1 and self.config.get("t5_quantized", False) and self.config.get("t5_quant_scheme") == "fp8-f16-accum" and not self.config.get("enable_cfg", False)
        if batch_prompts:
            # This backend preserves the single-prompt rounding in a batch.
            # Other backends keep their established per-prompt arithmetic.
            encoded = self.run_text_encoder_batch(unique_prompts)
            self.prompt_embeddings = {text: {key: value[index : index + 1] if value is not None else None for key, value in encoded.items()} for index, text in enumerate(unique_prompts)}
        else:
            original_prompt = self.input_info.prompt
            try:
                for text in unique_prompts:
                    self.input_info.prompt = text
                    self.prompt_embeddings[text] = self.run_text_encoder(self.input_info)
            finally:
                self.input_info.prompt = original_prompt
        return {"image_encoder_output": image_condition, "text_encoder_output": self.prompt_embeddings[self.prompts[0]]}

    def _prepare_text_inputs(self, start):
        if len(self.prompts) == 1:
            self.inputs["text_encoder_output"] = self.prompt_embeddings[self.prompts[0]]
            return
        groups = []
        for text in self.prompts:
            if groups and groups[-1][0] == text:
                groups[-1][1] += 1
            else:
                groups.append([text, 1])
        self.inputs["text_segments"] = [count for _, count in groups]
        self.inputs["text_encoder_output"] = {
            key: torch.cat([self.prompt_embeddings[text][key] for text, _ in groups], dim=1) for key, value in self.prompt_embeddings[self.prompts[0]].items() if value is not None
        }

    def _prepare_chunk_inputs(self, start, frames):
        pixels = self.get_proxy_chunk(start, frames).permute(1, 0, 2, 3).to(AI_DEVICE)
        self.inputs["proxy_features"] = self.proxy_encoder.infer(pixels).to(GET_DTYPE())
        self._prepare_text_inputs(start)

    def get_proxy_chunk(self, start, frames):
        return self.proxy_pixels[:, start : start + frames]

    def _run_steps(self, start, frames, total, step_indices=None):
        for step in range(self.scheduler.infer_steps) if step_indices is None else step_indices:
            self.check_stop()
            logger.info(f"==> step_index: {step + 1} / {self.scheduler.infer_steps}")
            with ProfilingContext4DebugL1("step_pre"):
                self.scheduler.step_pre(step, chunk_start=start)
            with ProfilingContext4DebugL1("🚀 infer_main"):
                self.model.infer(self.inputs)
            with ProfilingContext4DebugL1("step_post"):
                self.scheduler.step_post()
            if self.progress_callback:
                self.progress_callback(100 * (start * self.scheduler.infer_steps + (step + 1) * frames) / (total * self.scheduler.infer_steps), 100)

    def run_generation(self, step_indices=None):
        total = self.scheduler.latents.shape[1]
        self._prepare_chunk_inputs(0, total)
        self._run_steps(0, total, total, step_indices)
        return self.run_vae_decoder(self.scheduler.latents)

    @ProfilingContext4DebugL2("Run DiT")
    def run_main(self):
        self.init_run()
        self.gen_video = self.run_generation()
        self.gen_video_final = self.gen_video
        result = self.process_images_after_vae_decoder()
        self.end_run()
        return result

    @torch.no_grad()
    def _run_warmup(self):
        lazy_load = self.config.get("lazy_load", False)
        if lazy_load:
            self.vae_encoder, self.vae_decoder = self.load_vae()
            self.image_encoder = self.load_image_encoder()
        latent_frames = self.config.get("ar_config", {}).get("local_attn_size", 3) + self.config.get("ar_config", {}).get("num_frame_per_chunk", 3) + 1
        num_frames = get_input_value(self.config, "num_frames", None)
        if num_frames is None:
            num_frames = (latent_frames - 1) * self.config["vae_stride"][0] + 1
        try:
            for warmup_index, (height, width) in enumerate(self.get_warmup_resolutions()):
                logger.info("EdenLive warmup: {}x{}, {} frames", height, width, num_frames)
                self._prepare_warmup_inputs(warmup_index, height, width, num_frames)
                try:
                    self.inputs = self._encode_inputs(torch.zeros(3, height, width, device=AI_DEVICE), num_frames, prompts=[self.input_info.prompt])
                    self.scheduler.prepare(0, self.input_info.latent_shape, self.inputs["image_encoder_output"])
                    self.run_generation(step_indices=(0,))
                finally:
                    getattr(torch, AI_DEVICE).synchronize()
                    if self.config.get("cpu_offload", False) and self.config.get("offload_granularity", "block") == "model":
                        self.model.to_cpu()
                    self.clear_warmup_state()
        finally:
            self.input_info = None
            self.proxy_pixels = None
            self.prompt_embeddings = {}
            self.prompts = []
            if hasattr(self, "inputs"):
                del self.inputs

    def _prepare_warmup_inputs(self, warmup_index, height, width, num_frames):
        self.scheduler.generator = None
        stride_t, stride_h, stride_w = self.config["vae_stride"]
        prompt = self._WARMUP_PROMPTS[warmup_index]
        self.input_info = self.get_input_info_type("v2v")(prompt=prompt, negative_prompt=prompt, seed=0, num_frames=num_frames)
        self.input_info.latent_shape = [self.config["out_dim"], (num_frames - 1) // stride_t + 1, height // stride_h, width // stride_w]
        self.proxy_pixels = torch.zeros(self.input_info.latent_shape[1], height, width, 3, dtype=torch.uint8).permute(3, 0, 1, 2)

    def clear_warmup_state(self):
        self.scheduler.clear()
        self.reset_model_request_state()

    def clean_lazy_load_warmup(self):
        super().clean_lazy_load_warmup()
        del self.proxy_encoder

    def end_run(self):
        self.reset_model_request_state()
        self.proxy_pixels = None
        self.prompt_embeddings = {}
        self.prompts = []
        super().end_run()


class EdenLiveARRunner(WanStreamingVAERunnerMixin, AutoregressiveRunnerMixin, EdenLiveRunner):
    _WARMUP_SHAPES = ()
    model_class = EdenLiveARModel
    scheduler_class = EdenLiveARScheduler

    def run_segment(self, segment_idx=0, *, step_indices=None):
        chunk = self.config["ar_config"]["num_frame_per_chunk"]
        total = self.scheduler.latents.shape[1]
        start = segment_idx * chunk
        frames = min(chunk, total - start)
        self._prepare_chunk_inputs(start, frames)
        self._run_steps(start, frames, total, step_indices)

    def run_cache_commit(self, segment_idx):
        start = segment_idx * self.config["ar_config"]["num_frame_per_chunk"]
        with ProfilingContext4DebugL1("step_pre_in_rerun"):
            self.scheduler.step_pre(self.scheduler.infer_steps - 1, chunk_start=start, cache_update=True)
        with ProfilingContext4DebugL1("🚀 infer_main_in_rerun"):
            self.model.infer(self.inputs)

    def decode_segment_latents(self, segment_idx, segment_latents):
        chunk = self.config["ar_config"]["num_frame_per_chunk"]
        is_last = (segment_idx + 1) * chunk >= self.scheduler.latents.shape[1]
        return self.vae_decoder.cached_decode_withflag(segment_latents, segment_idx == 0, is_last)

    def _load_input_assets(self, height, width, fps):
        # Video metadata/cover decoding is CPU work independent of the first
        # text embedding. Keep both inside the request, while CUDA text work
        # overlaps that I/O. GPU model work remains on the caller's stream.
        original_prompt = self.input_info.prompt
        travel = self.config.get("prompt_travel")
        first_prompt = travel["prompt_travel_text"][0] if travel else original_prompt
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="edenlive-input") as executor:
            cover = executor.submit(prepare_cover, self.input_info.image_path, height, width)
            recording = executor.submit(self.load_recording, height, width, fps, cover)
            try:
                self.input_info.prompt = first_prompt
                encoded = self.run_text_encoder(self.input_info)
            finally:
                self.input_info.prompt = original_prompt
            proxy, image, frames = recording.result()
        return proxy, image, frames, {first_prompt: encoded}

    def _initial_prompt_texts(self):
        # Future prompt travel must not delay the first decoded chunk.
        return self.prompts[:1]

    def load_recording(self, height, width, fps, prepared_cover=None):
        # Live video input keeps num_frames at -1 so the scheduler allocates one chunk at a time.
        if isinstance(self.input_info.video_path, dict):
            image = prepared_cover.result() if prepared_cover is not None else prepare_cover(self.input_info.image_path, height, width)
            return None, image, -1
        self.recording_reader = RecordingReader(self.input_info.video_path, height, width, fps, self.input_info.num_frames, self.config["ar_config"]["num_frame_per_chunk"])
        image = prepared_cover.result() if prepared_cover is not None else prepare_cover(self.input_info.image_path, height, width)
        return None, image, self.recording_reader.num_frames

    def get_proxy_chunk(self, start, frames):
        if self.recording_reader is None:
            return super().get_proxy_chunk(start, frames)
        return self.recording_reader.next_chunk()

    def set_chunk_callback(self, callback):
        """Receive decoded (B,C,T,H,W) chunks in [-1,1] as callback(pixels, index, is_last).

        Async decoding delivers callbacks in order from a worker thread after
        the chunk is ready on GPU. Keep the callback short to avoid queuing output.
        """
        self.chunk_callback = callback

    def on_decoded_chunk(self, pixels, index, *, num_chunks):
        self.chunk_callback(pixels, index, index == num_chunks - 1)

    def prompt_schedule(self):
        return super().prompt_schedule(self.config["ar_config"]["num_frame_per_chunk"])

    def _prepare_text_inputs(self, start):
        index = start // self.config["ar_config"]["num_frame_per_chunk"]
        text = self.prompts[index] if len(self.prompts) > 1 else self.prompts[0]
        if text not in self.prompt_embeddings:
            original_prompt = self.input_info.prompt
            try:
                self.input_info.prompt = text
                self.prompt_embeddings[text] = self.run_text_encoder(self.input_info)
            finally:
                self.input_info.prompt = original_prompt
        self.inputs["text_encoder_output"] = self.prompt_embeddings[text]

    def run_generation(self, step_indices=None):
        total = self.scheduler.latents.shape[1]
        ar = self.config["ar_config"]
        chunk = ar["num_frame_per_chunk"]
        infer = self.model.transformer_infer
        infer.initialize_kv_cache(self.input_info.latent_shape)
        pools = infer.cache_pools
        num_chunks = (total + chunk - 1) // chunk
        on_chunk = partial(self.on_decoded_chunk, num_chunks=num_chunks) if self.chunk_callback is not None else None
        try:
            with self.streaming_decode(on_chunk=on_chunk) as decoder:
                overlap_commit = decoder.is_async and ar.get("overlap_vae_commit", False)
                if decoder.is_async:
                    infer.before_graph_capture = decoder.synchronize
                for start in range(0, total, chunk):
                    logger.info(f"start chunk {start // chunk + 1}/{num_chunks}")
                    chunk_profile = ProfilingContext4DebugL1(f"chunk {start // chunk + 1}/{num_chunks} end_to_end") if not decoder.is_async else nullcontext()
                    with chunk_profile:
                        frames = min(chunk, total - start)
                        segment_idx = start // chunk
                        self.run_segment(segment_idx, step_indices=step_indices)
                        latents = self.scheduler.latents[:, start : start + frames]
                        if overlap_commit and segment_idx > 0:
                            # Steady commit reads these latents. Chunk zero also
                            # writes the conditioned frame, so decode it afterwards.
                            decoder.submit(self.decode_segment_latents, segment_idx, latents)
                            self.run_cache_commit(segment_idx)
                        else:
                            self.run_cache_commit(segment_idx)
                            decoder.submit(self.decode_segment_latents, segment_idx, latents)
                decoded_chunks = decoder.finish()
        finally:
            infer.before_graph_capture = None
            try:
                if ar.get("kv_offload", False):
                    for pool in pools.values():
                        pool.sync_all()
            finally:
                self.model.transformer_infer.cache_pools = {}
                # Drop request aliases; the cache plugin owns retained
                # graph-bound storage, including after decode failures.
                pools.clear()
        # The public result is CPU-backed; avoid a second full video on GPU.
        return None if self.streaming_video_only else torch.cat([pixels.cpu() for pixels in decoded_chunks], dim=2)

    def _set_live_proxy(self, origin_video):
        # (stride * chunk, H, W, 3) pixel frames -> one RGB frame per latent step.
        stride = self.config["vae_stride"][0]
        frames = torch.from_numpy(origin_video[::stride]).to(device=AI_DEVICE)
        pixels = frames.permute(0, 3, 1, 2)
        self.inputs["proxy_features"] = self.proxy_encoder.infer(pixels).to(GET_DTYPE())
        return pixels

    def _publish_live_frames(self, pixels, index):
        frame = pixels[0].detach().float()
        images = ((frame + 1) / 2).clamp(0, 1).permute(1, 2, 3, 0).contiguous().clone()
        gen_video = images.permute(3, 0, 1, 2).unsqueeze(0)
        self.va_controller.pub_livestream(images, None, gen_video)

    def _release_live_cache(self, ar, pools):
        try:
            if ar.get("kv_offload", False):
                for pool in pools.values():
                    pool.sync_all()
        finally:
            self.model.transformer_infer.cache_pools = {}
            pools.clear()

    def run_main(self):
        pools = None
        self.va_controller = VAController(self)
        try:
            self.init_run()
            logger.info(f"init va_recorder: {self.va_controller.recorder} and va_reader: {self.va_controller.reader}")
            if self.va_controller.reader is None:
                return super().run_main()

            self.va_controller.start()
            logger.info("start ar edenlive generation")
            self.va_controller.before_control()

            ar = self.config["ar_config"]
            chunk = ar["num_frame_per_chunk"]
            infer = self.model.transformer_infer
            infer.initialize_kv_cache(self.input_info.latent_shape)
            pools = infer.cache_pools
            chunk_idx = 0
            start_frame = 0
            fail_count, max_fail_count = 0, 20

            with self.streaming_decode(on_chunk=self._publish_live_frames) as decoder:
                while True:
                    self.check_stop()
                    control = self.va_controller.next_control()
                    if control.action == "wait":
                        time.sleep(0.01)
                        continue

                    origin_video = self.va_controller.reader.get_video_segment(timeout=1)
                    if origin_video is None:
                        fail_count += 1
                        logger.warning(f"Failed to get video chunk {fail_count} times")
                        if fail_count > max_fail_count:
                            raise Exception(f"Failed to get video chunk {fail_count} times, stop reader")
                        continue

                    with ProfilingContext4DebugL1(f"live chunk {chunk_idx} end_to_end"):
                        self.check_stop()
                        pixels = self._set_live_proxy(origin_video)
                        logger.info(f"EdenLive live chunk {chunk_idx}, video shape: {origin_video.shape} -> {pixels.shape}")

                        self._run_steps(start_frame, chunk, start_frame + chunk)
                        decoder.submit(self.vae_decoder.cached_decode_withflag, self.scheduler.latents[:, :chunk].clone(), start_frame == 0, False)

                        with ProfilingContext4DebugL1("step_pre_in_rerun"):
                            self.scheduler.step_pre(self.scheduler.infer_steps - 1, chunk_start=start_frame, cache_update=True)
                        with ProfilingContext4DebugL1("🚀 infer_main_in_rerun"):
                            self.model.infer(self.inputs)

                        start_frame += chunk
                        chunk_idx += 1
                        fail_count = 0
        finally:
            if pools is not None:
                self._release_live_cache(ar, pools)
            if getattr(self, "va_controller", None) is not None:
                self.va_controller.clear()
                self.va_controller = None


@RUNNER_REGISTER("wan21_edenlive")
class Wan21EdenLiveRunner(EdenLiveRunner, WanRunner):
    _SUPPORTS_GENERIC_WARMUP = True


@RUNNER_REGISTER("wan22_edenlive")
class Wan22EdenLiveRunner(EdenLiveRunner, Wan22DenseRunner):
    _SUPPORTS_GENERIC_WARMUP = True
    _WARMUP_SHAPES = ((512, 512), (704, 1280))


@RUNNER_REGISTER("wan21_edenlive_ar")
class Wan21EdenLiveARRunner(EdenLiveARRunner, WanRunner):
    _SUPPORTS_GENERIC_WARMUP = True


@RUNNER_REGISTER("wan22_edenlive_ar")
class Wan22EdenLiveARRunner(EdenLiveARRunner, Wan22DenseRunner):
    _SUPPORTS_GENERIC_WARMUP = True
