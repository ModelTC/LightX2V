import gc
import json
import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
import torchvision.transforms.functional as TF
from PIL import Image
from loguru import logger

from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.envs import *
from lightx2v.utils.global_paras import CALIB
from lightx2v.utils.image_io import save_rgb_image
from lightx2v.utils.input_info import ShapeState
from lightx2v.utils.profiler import *
from lightx2v.utils.request_defaults import get_input_value
from lightx2v.utils.utils import is_main_process, mux_audio_from_video, save_to_video, wan_vae_to_comfy
from lightx2v.utils.video_io import publish_video
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


# Process-wide call count for the periodic full pass in DefaultRunner._collect_garbage().
_GC_COLLECT_CALLS = 0


class DefaultRunner(BaseRunner):
    input_info_state = ShapeState

    def __init__(self, config):
        super().__init__(config)
        self.progress_callback = None
        self.reuse_cache_path = self.config.get("reuse_cache_path")
        if self.enable_reuse and not self.reuse_cache_path:
            raise ValueError("enable_reuse requires reuse_cache_path")
        self.reuse_cache_dir = None
        self.reuse_cache_stage_dir = None
        self.final_result_path = None
        self.previous_result_path = None
        self.work_result_path = None
        self.set_init_device()
        self.init_scheduler()

    def reuse_key(self):
        raise NotImplementedError

    def reuse_inputs_path(self, cache_dir):
        rank = dist.get_rank() if dist.is_initialized() else 0
        return os.path.join(cache_dir, f"inputs_rank_{rank:05d}.pt")

    def reuse_input_info(self):
        return {}

    def load_reuse_state(self, map_location=AI_DEVICE):
        manifest_path = os.path.join(self.reuse_cache_dir, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise RuntimeError(f"No previous successful {type(self).__name__} request is available for reuse")
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest["reuse_key"] != self.reuse_key():
            raise ValueError("Reuse inputs must match the previous successful request")
        self.previous_result_path = manifest["result_path"]
        return torch.load(self.reuse_inputs_path(self.reuse_cache_dir), map_location=map_location, weights_only=True)

    def load_reused_inputs(self):
        cached = self.load_reuse_state()
        for name, value in cached["input_info"].items():
            setattr(self.input_info, name, value)
        logger.info("[Reuse] Loaded the previous request's input encoder output from disk")
        return cached["inputs"]

    def save_reuse_inputs(self):
        torch.save(
            {"inputs": self.inputs, "input_info": self.reuse_input_info()},
            self.reuse_inputs_path(self.reuse_cache_stage_dir),
        )

    def get_local_output_path(self):
        path = self.input_info.save_result_path
        if self.input_info.return_result_tensor or not path or path.startswith(("http://", "https://", "rtmp://")):
            return None
        return path

    def prepare_reuse_output(self):
        self.reuse_cache_dir = None
        self.reuse_cache_stage_dir = None
        self.final_result_path = None
        self.previous_result_path = None
        self.work_result_path = None

        if not self.enable_reuse:
            return

        output_path = self.get_local_output_path()
        if output_path is not None:
            self.final_result_path = Path(output_path).resolve()
            self.reuse_cache_dir = os.path.abspath(os.path.expanduser(self.reuse_cache_path))
            self.reuse_cache_stage_dir = f"{self.reuse_cache_dir}.tmp"
        elif self.reuse:
            raise ValueError(f"{type(self).__name__} reuse requires a local output and return_result_tensor=false")

    def stage_reuse_cache(self):
        if self.reuse_cache_dir is None:
            return

        if is_main_process():
            shutil.rmtree(self.reuse_cache_stage_dir, ignore_errors=True)
            os.makedirs(self.reuse_cache_stage_dir)
        if dist.is_initialized():
            dist.barrier()

        if self.reuse:
            shutil.copy2(
                self.reuse_inputs_path(self.reuse_cache_dir),
                self.reuse_inputs_path(self.reuse_cache_stage_dir),
            )
        else:
            self.save_reuse_inputs()

        if dist.is_initialized():
            dist.barrier()
        if is_main_process():
            with open(os.path.join(self.reuse_cache_stage_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"reuse_key": self.reuse_key(), "result_path": str(self.final_result_path)},
                    f,
                    ensure_ascii=False,
                    sort_keys=True,
                )

    def commit_reuse_result(self):
        if self.reuse_cache_dir is None or not is_main_process():
            return

        cache_backup_dir = f"{self.reuse_cache_dir}.old"
        shutil.rmtree(cache_backup_dir, ignore_errors=True)
        cache_backed_up = os.path.isdir(self.reuse_cache_dir)
        if cache_backed_up:
            os.replace(self.reuse_cache_dir, cache_backup_dir)
        try:
            os.replace(self.reuse_cache_stage_dir, self.reuse_cache_dir)
            if self.work_result_path is not None:
                publish_video(self.work_result_path, self.final_result_path)
        except Exception:
            shutil.rmtree(self.reuse_cache_dir, ignore_errors=True)
            if cache_backed_up:
                os.replace(cache_backup_dir, self.reuse_cache_dir)
            raise
        shutil.rmtree(cache_backup_dir, ignore_errors=True)

    def discard_reuse_result(self):
        if not is_main_process():
            return
        if self.reuse_cache_stage_dir:
            shutil.rmtree(self.reuse_cache_stage_dir, ignore_errors=True)
        if self.work_result_path is not None:
            self.work_result_path.unlink(missing_ok=True)

    def warmup(self):
        if not self.config.get("warmup", False):
            return
        if self.config.get("disagg_mode"):
            raise NotImplementedError("Warmup does not support disaggregated inference")
        if self.config.get("unload_modules", False):
            raise NotImplementedError("Warmup does not support unload_modules")
        if self.config.get("feature_caching", "NoCaching") not in self.get_warmup_feature_caching_modes():
            raise NotImplementedError("Warmup does not support feature caching")

        self.run_warmup()

        torch_device_module.synchronize()
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.barrier()

    def get_warmup_feature_caching_modes(self):
        return ("NoCaching",)

    def run_warmup(self):
        raise NotImplementedError(f"Warmup is not supported for {type(self).__name__}")

    def init_modules(self):
        logger.info("Initializing runner modules...")
        if not self.config.get("lazy_load", False) and not self.config.get("unload_modules", False):
            self.load_model()
        elif self.config.get("lazy_load", False):
            assert self.config.get("cpu_offload", False)
        if hasattr(self, "model") and self.model is not None:
            self.model.set_scheduler(self.scheduler)  # set scheduler to model
        task = self.supported_tasks[0] if len(self.supported_tasks) == 1 else None
        if task == "i2v":
            self.run_input_encoder = self._run_input_encoder_local_i2v
        elif task == "flf2v":
            self.run_input_encoder = self._run_input_encoder_local_flf2v
        elif task == "t2v":
            self.run_input_encoder = self._run_input_encoder_local_t2v
        elif task == "vace":
            self.run_input_encoder = self._run_input_encoder_local_vace
        elif task == "animate":
            self.run_input_encoder = self._run_input_encoder_local_animate
        elif task in ["s2v", "rs2v"]:
            self.run_input_encoder = self._run_input_encoder_local_s2v
        elif task == "t2av":
            self.run_input_encoder = self._run_input_encoder_local_t2av
        elif task == "i2av":
            self.run_input_encoder = self._run_input_encoder_local_i2av
        elif task == "sr":
            self.run_input_encoder = self._run_input_encoder_local_sr

        self.config.lock()  # lock config to avoid modification

    def set_init_device(self):
        if self.config.get("cpu_offload", False):
            self.init_device = torch.device("cpu")
        else:
            self.init_device = torch.device(AI_DEVICE)

    def load_vsr_model(self):
        if "video_super_resolution" in self.config:
            from lightx2v.models.runners.vsr.vsr_wrapper import VSRWrapper

            logger.info("Loading VSR model...")
            return VSRWrapper(self.config["video_super_resolution"]["model_path"])
        else:
            return None

    @ProfilingContext4DebugL2("Load models")
    def load_model(self):
        self.model = self.load_transformer()
        self.text_encoders = self.load_text_encoder()
        self.image_encoder = self.load_image_encoder()
        self.vae_encoder, self.vae_decoder = self.load_vae()
        self.vsr_model = self.load_vsr_model() if "video_super_resolution" in self.config else None

    def get_num_frames(self):
        value = getattr(self.input_info, "num_frames", None)
        return int(get_input_value(self.config, "num_frames") if value is None else value)

    def get_target_size(self):
        size = getattr(self.input_info, "size", None)
        if size:
            return int(size[0]), int(size[1])
        return int(get_input_value(self.config, "size")[0]), int(get_input_value(self.config, "size")[1])

    def set_progress_callback(self, callback):
        self.progress_callback = callback

    def run_segment(self, segment_idx=0):
        infer_steps = self.model.scheduler.infer_steps

        for step_index in range(infer_steps):
            # only for single segment, check stop signal every step
            with ProfilingContext4DebugL1(
                f"Run Dit every step",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_per_step_dit_duration,
                metrics_labels=[step_index + 1, infer_steps],
            ):
                if self.video_segment_num == 1:
                    self.check_stop()
                logger.info(f"==> step_index: {step_index + 1} / {infer_steps}")

                with ProfilingContext4DebugL1("step_pre"):
                    self.model.scheduler.step_pre(step_index=step_index)

                with ProfilingContext4DebugL1("🚀 infer_main"):
                    self.model.infer(self.inputs)

                with ProfilingContext4DebugL1("step_post"):
                    self.model.scheduler.step_post()

                if self.progress_callback:
                    current_step = segment_idx * infer_steps + step_index + 1
                    total_all_steps = self.video_segment_num * infer_steps
                    self.progress_callback((current_step / total_all_steps) * 100, 100)

        if segment_idx is not None and segment_idx == self.video_segment_num - 1:
            del self.inputs

        return self.model.scheduler.latents

    def _collect_garbage(self):
        """Run a full GC without rescanning objects that survived earlier runs.

        A full ``gc.collect()`` walks every tracked object, so its cost grows
        with the heap. Objects that only ever accumulate (for example the two
        small lists torch 2.9.0/2.9.1 leaks per ``torch.compile``'d call,
        pytorch/pytorch#174468) make a per-request forced GC grow by
        milliseconds per request and add seconds per request after a day.

        With ``gc_freeze_survivors`` (default true) the survivors of each
        collection move to the permanent generation (``gc.freeze()``), so the
        next collection only walks objects created since. Reference counting
        still frees frozen objects; only cyclic garbage among them waits for
        the periodic full pass every ``gc_full_collect_every`` calls (default
        200, 0 disables), which unfreezes and collects everything once. The
        call count is process-wide, so a runner dropped while frozen is still
        released by the next periodic pass of any runner;
        ``base_runner.release_frozen_gc()`` releases it immediately.

        Skipped with ``lazy_load`` / ``unload_modules``: those modes drop and
        rebuild the model every request, and a frozen model caught in a
        reference cycle would stay in memory until the next full pass.
        """
        if not self.config.get("gc_freeze_survivors", True) or self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            gc.collect()
            return
        global _GC_COLLECT_CALLS
        _GC_COLLECT_CALLS += 1
        every = int(self.config.get("gc_full_collect_every", 200))
        if every > 0 and _GC_COLLECT_CALLS % every == 0:
            gc.unfreeze()
        gc.collect()
        gc.freeze()

    def maybe_empty_cache(self, *, force: bool = False, collect_garbage: bool = False) -> bool:
        """Collect Python garbage when requested and release cached device memory under pressure."""
        gib = 1024**3
        min_free_bytes = float(self.config.get("empty_cache_min_free_gib", 4)) * gib
        min_reclaimable_bytes = float(self.config.get("empty_cache_min_reclaimable_gib", 2)) * gib

        if AI_DEVICE == "mps":
            free_bytes = max(torch_device_module.recommended_max_memory() - torch_device_module.driver_allocated_memory(), 0)
        else:
            free_bytes, _ = torch_device_module.mem_get_info()
        check_cache = force or free_bytes < min_free_bytes
        if collect_garbage or check_cache:
            self._collect_garbage()
        if not check_cache:
            return False

        if AI_DEVICE == "mps":
            allocated_bytes = torch_device_module.current_allocated_memory()
            reserved_bytes = torch_device_module.driver_allocated_memory()
            recommended_max_bytes = torch_device_module.recommended_max_memory()
            free_bytes = max(recommended_max_bytes - reserved_bytes, 0)
            memory_info = (
                f"headroom={free_bytes / gib:.2f} GiB, current_allocated={allocated_bytes / gib:.2f} GiB, "
                f"driver_allocated={reserved_bytes / gib:.2f} GiB, recommended_max={recommended_max_bytes / gib:.2f} GiB"
            )
        else:
            allocated_bytes = torch_device_module.memory_allocated()
            reserved_bytes = torch_device_module.memory_reserved()
            memory_info = f"free={free_bytes / gib:.2f} GiB, allocated={allocated_bytes / gib:.2f} GiB, reserved={reserved_bytes / gib:.2f} GiB"
        reclaimable_bytes = max(reserved_bytes - allocated_bytes, 0)

        if force or reclaimable_bytes >= min_reclaimable_bytes:
            logger.info(f"[Memory] Emptying {AI_DEVICE} cache: {memory_info}, reclaimable={reclaimable_bytes / gib:.2f} GiB, force={force}")
            torch_device_module.empty_cache()
            return True

        return False

    def end_run(self):
        release_transformer = self.config.get("lazy_load", False) or self.config.get("unload_modules", False)
        if self.model is not None:
            self.model.scheduler.clear()
        elif hasattr(self, "scheduler") and self.scheduler is not None:
            self.scheduler.clear()
        if hasattr(self, "inputs"):
            del self.inputs
        self.input_info = None
        if release_transformer:
            self.scheduler.transformer_infer = None
            models = self.model.model if hasattr(self.model, "model") and len(self.model.model) == 2 else (self.model,)
            for model in filter(None, models):
                if hasattr(model.transformer_infer, "offload_manager"):
                    del model.transformer_infer.offload_manager
            self.model = None
            models = model = None
        if self.config.get("do_mm_calib", False):
            calib_path = os.path.join(os.getcwd(), "calib.pt")
            torch.save(CALIB, calib_path)
            logger.info(f"[CALIB] Saved calibration data successfully to: {calib_path}")
        self.maybe_empty_cache(collect_garbage=release_transformer)

    def read_image_input(self, img_path):
        if isinstance(img_path, Image.Image):
            img_ori = img_path
        else:
            img_ori = Image.open(img_path).convert("RGB")

        if GET_RECORDER_MODE():
            width, height = img_ori.size
            monitor_cli.lightx2v_input_image_len.observe(width * height)
        img = TF.to_tensor(img_ori).sub_(0.5).div_(0.5).unsqueeze(0).to(self.init_device)
        self.input_info.original_size = img_ori.size

        return img, img_ori

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_i2v(self):
        img, img_ori = self.read_image_input(self.input_info.image_path)
        clip_encoder_out = self.run_image_encoder(img) if self.config.get("use_image_encoder", True) else None
        vae_encode_out, latent_shape = self.run_vae_encoder(img_ori if self.vae_encoder_need_img_original else img)
        self.input_info.latent_shape = latent_shape  # Important: set latent_shape in input_info
        text_encoder_output = self.run_text_encoder(self.input_info)
        self.maybe_empty_cache()
        return self.get_encoder_output_i2v(clip_encoder_out, vae_encode_out, text_encoder_output, img)

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_t2v(self):
        self.input_info.latent_shape = self.get_latent_shape_with_target_hw()  # Important: set latent_shape in input_info
        text_encoder_output = self.run_text_encoder(self.input_info)
        self.maybe_empty_cache()
        return {
            "text_encoder_output": text_encoder_output,
            "image_encoder_output": None,
        }

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_flf2v(self):
        first_frame, _ = self.read_image_input(self.input_info.image_path)
        last_frame, _ = self.read_image_input(self.input_info.last_frame_path)
        clip_encoder_out = self.run_image_encoder(first_frame, last_frame) if self.config.get("use_image_encoder", True) else None
        vae_encode_out, latent_shape = self.run_vae_encoder(first_frame, last_frame)
        self.input_info.latent_shape = latent_shape  # Important: set latent_shape in input_info
        text_encoder_output = self.run_text_encoder(self.input_info)
        self.maybe_empty_cache()
        return self.get_encoder_output_i2v(clip_encoder_out, vae_encode_out, text_encoder_output)

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_vace(self):
        ref_images = self.input_info.ref_image_paths
        target_height, target_width = self.get_target_size()
        src_video, src_mask, src_ref_images = self.prepare_source(
            [self.input_info.video_path or None],
            [self.input_info.mask_path or None],
            [ref_images or None],
            (target_width, target_height),
        )
        self.src_ref_images = src_ref_images

        vae_encoder_out, latent_shape = self.run_vae_encoder(src_video, src_ref_images, src_mask)
        self.input_info.latent_shape = latent_shape  # Important: set latent_shape in input_info
        text_encoder_output = self.run_text_encoder(self.input_info)
        self.maybe_empty_cache()
        return self.get_encoder_output_i2v(None, vae_encoder_out, text_encoder_output)

    @ProfilingContext4DebugL2("Run Text Encoder")
    def _run_input_encoder_local_animate(self):
        text_encoder_output = self.run_text_encoder(self.input_info)
        self.maybe_empty_cache()
        return self.get_encoder_output_i2v(None, None, text_encoder_output, None)

    def _run_input_encoder_local_s2v(self):
        pass

    def init_run(self):
        self.gen_video_final = None
        self.get_video_segment_num()

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.model = self.load_transformer()
            self.model.set_scheduler(self.scheduler)

        self.model.scheduler.input_info = self.input_info
        self.model.scheduler.prepare(seed=self.input_info.seed, latent_shape=self.input_info.latent_shape, image_encoder_output=self.inputs["image_encoder_output"])
        if self.config.get("model_cls") == "wan2.2" and self.input_info.task in ["i2v", "s2v", "rs2v"]:
            self.inputs["image_encoder_output"]["vae_encoder_out"] = None

        if hasattr(self, "sr_version") and self.sr_version is not None:
            self.lq_latents_shape = self.model.scheduler.latents.shape
            self.model_sr.set_scheduler(self.scheduler_sr)
            self.config_sr["is_sr_running"] = True
            self.inputs_sr = self.run_input_encoder()
            self.config_sr["is_sr_running"] = False

    @ProfilingContext4DebugL2("Run DiT")
    def run_main(self):
        self.init_run()
        for segment_idx in range(self.video_segment_num):
            logger.info(f"🔄 start segment {segment_idx + 1}/{self.video_segment_num}")
            with ProfilingContext4DebugL1(
                f"segment end2end {segment_idx + 1}/{self.video_segment_num}",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_segments_end2end_duration,
                metrics_labels=["DefaultRunner"],
            ):
                self.check_stop()
                # 1. default do nothing
                self.init_run_segment(segment_idx)
                # 2. main inference loop
                latents = self.run_segment(segment_idx)
                # 3. vae decoder
                if self.config.get("use_stream_vae", False):
                    frames = []
                    for frame_segment in self.run_vae_decoder_stream(latents):
                        frames.append(frame_segment)
                        logger.info(f"frame sagment: {len(frames)} done")
                    self.gen_video = torch.cat(frames, dim=2)
                else:
                    self.gen_video = self.run_vae_decoder(latents)
                # 4. default do nothing
                self.end_run_segment(segment_idx)
        gen_video_final = self.process_images_after_vae_decoder()
        self.end_run()
        return gen_video_final

    @ProfilingContext4DebugL1("Run VAE Decoder", recorder_mode=GET_RECORDER_MODE(), metrics_func=monitor_cli.lightx2v_run_vae_decode_duration, metrics_labels=["DefaultRunner"])
    def run_vae_decoder(self, latents):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.vae_decoder = self.load_vae_decoder()
        images = self.vae_decoder.decode(latents.to(GET_DTYPE()))
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.vae_decoder
            self.maybe_empty_cache()
        return images

    @ProfilingContext4DebugL1("Run VAE Decoder Stream", recorder_mode=GET_RECORDER_MODE(), metrics_func=monitor_cli.lightx2v_run_vae_decode_duration, metrics_labels=["DefaultRunner"])
    def run_vae_decoder_stream(self, latents):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.vae_decoder = self.load_vae_decoder()

        for frame_segment in self.vae_decoder.decode_stream(latents.to(GET_DTYPE())):
            yield frame_segment

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.vae_decoder
            self.maybe_empty_cache()

    def get_output_fps(self):
        return getattr(self.input_info, "output_fps", None) or self.config.get("fps", 16)

    def save_image_tensor(self, image: torch.Tensor, output_path: str | Path, *, channels_first: bool = True):
        """Save one RGB(A) image (CHW by default, HWC if channels_first=False), either uint8 or normalized to [0, 1]."""
        method = self.config.get("save_image_method", "opencv")
        with no_sync_profiling(), ProfilingContext4DebugL1(f"Save Image ({method}): {output_path}", time_unit="ms"):
            pixels = image.detach()
            if channels_first:
                pixels = pixels.permute(1, 2, 0)
            if pixels.is_floating_point():
                # Use a private buffer so in-place conversion leaves the decoder output intact.
                pixels = pixels.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
                pixels = pixels.mul_(255).round_().clamp_(0, 255).to(torch.uint8)
            save_rgb_image(pixels.cpu().numpy(), output_path, method)

    def process_images_after_vae_decoder(self):
        return_result_tensor = self.input_info.return_result_tensor
        save_result = self.input_info.save_result_path is not None
        main_process = not dist.is_initialized() or dist.get_rank() == 0

        should_process = return_result_tensor or (save_result and main_process)
        if not should_process:
            self.gen_video_final = None
            return {"video": None}

        with ProfilingContext4DebugL2("wan_vae_to_comfy"):
            self.gen_video_final = wan_vae_to_comfy(self.gen_video_final)

        if return_result_tensor:
            self.gen_video_final = self.gen_video_final.cpu()
            return {"video": self.gen_video_final}

        # Reaching here means should_process was true because this is the main
        # process and a save path was provided.
        fps = self.get_output_fps()

        out_path = self.input_info.save_result_path
        img_in = (getattr(self.input_info, "image_path", None) or "").strip()
        vid_in = (getattr(self.input_info, "video_path", None) or "").strip()
        sr_from_image_only = self.input_info.task == "sr" and bool(img_in) and not bool(vid_in)

        if sr_from_image_only:
            logger.info("🖼 Start to save SR image (image_path input, no video_path) 🖼")
            self.save_image_tensor(self.gen_video_final[0], out_path, channels_first=False)
            logger.info(f"✅ Image saved successfully to: {out_path} ✅")
        else:
            logger.info(f"🎬 Start to save video 🎬")

            save_to_video(self.gen_video_final, out_path, fps=fps, method="ffmpeg")
            if self.input_info.task in ("sr", "animate"):
                input_video_path = getattr(self.input_info, "video_path", "")
                if input_video_path:
                    muxed_path = mux_audio_from_video(
                        input_video_path,
                        out_path,
                        prefer_copy=self.config.get("audio_mux_prefer_copy", True),
                    )
                    if muxed_path:
                        logger.info(f"Audio muxed from input video: {input_video_path}")
            logger.info(f"✅ Video saved successfully to: {out_path} ✅")
        return {"video": None}

    @ProfilingContext4DebugL1("RUN pipeline", recorder_mode=GET_RECORDER_MODE(), metrics_func=monitor_cli.lightx2v_worker_request_duration, metrics_labels=["DefaultRunner"])
    def run_pipeline(self, input_info):
        if GET_RECORDER_MODE():
            monitor_cli.lightx2v_worker_request_count.inc()
        self.input_info = input_info

        self.inputs = self.run_input_encoder()

        gen_video_final = self.run_main()

        if GET_RECORDER_MODE():
            monitor_cli.lightx2v_worker_request_success.inc()
        return gen_video_final

    def switch_lora(self, lora_path: str, strength: float = 1.0):
        """
        Switch LoRA weights dynamically by calling weight modules' update_lora method.
        If an empty lora_path is provided, it removes LoRA weights by calling weight
        modules' remove_lora method.

        This method allows switching LoRA weights at runtime without reloading the model.
        It calls the model's _update_lora method, which updates LoRA weights in pre_weight,
        transformer_weights, and post_weight modules. Or removes LoRA weights if lora_path
        is empty.

        Args:
            lora_path: Path to the LoRA safetensors file
            strength: LoRA strength (default: 1.0)

        Returns:
            bool: True if LoRA was successfully switched, False otherwise
        """
        if self.config.get("lora_mode", "merge") not in ("separate", "consumer"):
            raise ValueError("switch_lora requires lora_mode='separate' or 'consumer'")
        if not hasattr(self, "model") or self.model is None:
            logger.error("Model not loaded. Please load model first.")
            return False

        if not hasattr(self.model, "_update_lora"):
            logger.error("Model does not support LoRA switching")
            return False

        try:
            if lora_path == "":
                if hasattr(self.model, "_remove_lora"):
                    logger.info("Removing LoRA weights")
                    self.model._remove_lora()
                    logger.info("LoRA removed successfully")
                    return True
                else:
                    logger.error("Model does not support LoRA removal.")
                    return False
            else:
                logger.info(f"Switching LoRA to: {lora_path} with strength={strength}")
                self.model._update_lora(lora_path, strength)
                logger.info("LoRA switched successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to switch LoRA: {e}")
            return False

    def switch_lora_multi(self, resolved_items: list):
        """
        Apply one or more runtime LoRA adapters using the same primitives as
        :meth:`switch_lora` (``model._load_lora_file`` + ``model._update_lora``).

        - **Empty** ``resolved_items``: remove LoRA (same as ``switch_lora(\"\")``).
        - **One** ``(path, strength)``: same as ``switch_lora(path, strength)``.
        - **Multiple**: load each file with ``model._load_lora_file`` (identical to the
          single-file path inside ``_update_lora``), scale tensors by per-item strength,
          sum by key, then one ``_update_lora(merged, 1.0)``. Upstream has no separate
          multi-file dynamic API; this keeps the per-file load path aligned with
          ``switch_lora``.

        Args:
            resolved_items: List of ``(absolute_path_str, strength)`` tuples.

        Returns:
            bool: True on success, False otherwise.
        """
        if self.config.get("lora_mode", "merge") not in ("separate", "consumer"):
            raise ValueError("switch_lora_multi requires lora_mode='separate' or 'consumer'")
        if not hasattr(self, "model") or self.model is None:
            logger.error("Model not loaded. Please load model first.")
            return False
        if not hasattr(self.model, "_update_lora"):
            logger.error("Model does not support LoRA switching")
            return False
        try:
            if not resolved_items:
                return self.switch_lora("", 1.0)
            if len(resolved_items) == 1:
                path, strength = resolved_items[0]
                return self.switch_lora(path, float(strength))
            merged = None
            for path, strength in resolved_items:
                if not os.path.isfile(path):
                    logger.warning(f"LoRA file missing: {path}")
                    return False
                weight_dict = self.model._load_lora_file(path)
                s = float(strength)
                if merged is None:
                    merged = {k: v * s for k, v in weight_dict.items()}
                else:
                    for k, v in weight_dict.items():
                        if k in merged:
                            merged[k] = merged[k] + v * s
            logger.info(f"Switching LoRA ({len(resolved_items)} files fused; same _load_lora_file + _update_lora as single): {resolved_items}")
            self.model._update_lora(merged, 1.0)
            logger.info("LoRA switched successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to switch LoRA (multi): {e}")
            return False

    def __del__(self, _empty_cache=getattr(torch_device_module, "empty_cache", None), _gc_collect=gc.collect):
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "text_encoders"):
            del self.text_encoders
        if hasattr(self, "image_encoder"):
            del self.image_encoder
        if hasattr(self, "vae_encoder"):
            del self.vae_encoder
        if hasattr(self, "vae_decoder"):
            del self.vae_decoder

        _empty_cache()
        _gc_collect()
