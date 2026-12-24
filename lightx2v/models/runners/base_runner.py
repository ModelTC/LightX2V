import functools
import gc
import os
from abc import ABC
from pathlib import Path

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.models.runners.registry import get_model_spec
from lightx2v.models.runners.request_args import COMMON
from lightx2v.utils.input_info import InputInfo, build_input_info_type
from lightx2v.utils.outputs import Output
from lightx2v.utils.utils import seed_all
from lightx2v_platform.base.global_var import AI_DEVICE


def release_frozen_gc() -> int:
    """Unfreeze the GC and run a full collection; returns the number of objects collected.

    ``gc.collect()`` skips objects in the permanent generation, which is where
    ``BaseRunner._maybe_freeze_gc()`` and ``DefaultRunner._collect_garbage()``
    put long-lived objects. A runner holds itself in reference cycles (for
    example ``self.run_input_encoder`` is one of its own bound methods), so a
    runner dropped while frozen is not freed by a plain ``gc.collect()`` and
    its ``__del__`` never runs. Call this after dropping or replacing a runner
    in a long-lived process to release its models right away; otherwise they
    are released at the next periodic full pass of ``_collect_garbage()``.
    """
    gc.unfreeze()
    return gc.collect()


class BaseRunner(ABC):
    """Abstract base class for all Runners

    Defines interface methods that all subclasses must implement
    """

    supported_lora_modes = ("merge",)

    input_info_state = InputInfo

    def __init__(self, config):
        self.config = config
        lora_mode = config.get("lora_mode", "merge")
        if lora_mode not in self.supported_lora_modes:
            raise ValueError(f"{type(self).__name__} does not support lora_mode={lora_mode!r}; expected {self.supported_lora_modes}")
        task = config.get("task")
        if task is not None and task not in get_model_spec(config["model_cls"]).tasks:
            raise ValueError(f"{type(self).__name__} does not support task {task!r}")
        self.supported_tasks = self.get_supported_tasks()
        self._input_info_types = {}
        self.vae_encoder_need_img_original = False
        self.input_info = None
        self._outputs = []
        self.enable_reuse = config.get("enable_reuse", False)
        self.reuse = False
        self.reuse_prefix_segments = 0
        self._gc_frozen = False  # one-shot guard for _maybe_freeze_gc()
        self._init_modules_depth = 0
        self._warmup_done = False

    def __init_subclass__(cls, **kwargs):
        """Install common lifecycle hooks around runner entry points."""
        super().__init_subclass__(**kwargs)

        run_pipeline_fn = cls.__dict__.get("run_pipeline")
        if run_pipeline_fn is not None and not getattr(run_pipeline_fn, "_gc_freeze_wrapped", False):

            @functools.wraps(run_pipeline_fn)
            def run_pipeline(self, *args, **kwargs):
                result = run_pipeline_fn(self, *args, **kwargs)
                self._maybe_freeze_gc()
                return result

            run_pipeline._gc_freeze_wrapped = True
            cls.run_pipeline = run_pipeline

        init_modules_fn = cls.__dict__.get("init_modules")
        if init_modules_fn is not None and not getattr(init_modules_fn, "_warmup_wrapped", False):

            @functools.wraps(init_modules_fn)
            def init_modules(self, *args, **kwargs):
                depth = getattr(self, "_init_modules_depth", 0)
                self._init_modules_depth = depth + 1
                try:
                    result = init_modules_fn(self, *args, **kwargs)
                finally:
                    self._init_modules_depth = depth

                if depth == 0 and not self._warmup_done:
                    self.warmup()
                    self._warmup_done = True
                return result

            init_modules._warmup_wrapped = True
            cls.init_modules = init_modules

    def warmup(self):
        """Reject explicit warmup when a runner has no implementation."""
        if self.config.get("warmup", False):
            raise NotImplementedError(f"Warmup is not supported for {type(self).__name__}")

    def close(self):
        """Release resources after the last request."""
        close_weights = getattr(getattr(self, "model", None), "close_numa_cpu_weights", None)
        if close_weights is not None:
            close_weights()

    def get_supported_tasks(self):
        """Return tasks accepted by this initialized runner."""
        return get_model_spec(self.config["model_cls"]).get_tasks(self.config)

    def create_input_info(self, request_data):
        """Apply startup defaults, then explicit request values, to a fresh context.

        Subclasses can validate merged values or resolve model-specific defaults
        here. Internal warmup also uses this method, without task admission checks.
        """
        task = request_data["task"]
        input_info_cls = self.get_input_info_type(task)
        input_info = input_info_cls()
        # Fixed context fields and request defaults remain separate in config.
        input_info.update(self.config, copy_nested=True)
        input_info.update(self.config.get("request_defaults", {}), copy_nested=True)
        input_info.update(request_data)

        if isinstance(input_info.save_result_path, (str, os.PathLike)):
            input_info.save_result_path = os.path.expanduser(input_info.save_result_path)

        if "aspect_ratio" in request_data and "size" not in request_data:
            input_info.size = []

        input_info.seed = self.resolve_request_seed(request_data)
        return input_info

    def get_input_info_type(self, task):
        if task not in self._input_info_types:
            spec = get_model_spec(self.config["model_cls"])
            arguments = COMMON | spec.get_input_arguments(self.config, task)
            name = f"{type(self).__name__}_{task}_InputInfo"
            self._input_info_types[task] = build_input_info_type(name, arguments, self.input_info_state)
        return self._input_info_types[task]

    def resolve_request_seed(self, request_data):
        default_seed = self.config.get("request_defaults", {}).get("seed")
        return request_data.get("seed", 42 if default_seed is None else default_seed)

    def supports_negative_prompt(self):
        return self.config.get("enable_cfg", False)

    def get_supported_request_fields(self, task):
        """Return supported request fields for the given task."""
        return get_model_spec(self.config["model_cls"]).get_fields(self.config, task)

    def prepare_request(self, request_data):
        """Validate explicit fields before merging startup defaults.

        None means omitted; false, zero and empty containers remain explicit.
        A startup field need not be supported as a per-request override.
        """
        request_data = {key: value for key, value in request_data.items() if value is not None}
        task = request_data.get("task")
        if task is None:
            if len(self.supported_tasks) > 1:
                raise ValueError("task is required when the runner supports multiple tasks")
            task = self.supported_tasks[0]
        request_data["task"] = task
        if task not in self.supported_tasks:
            task_names = ", ".join(self.supported_tasks)
            raise ValueError(f"Task {task!r} is not supported by this runner; expected one of: {task_names}")
        unsupported_fields = set(request_data) - self.get_supported_request_fields(task)
        if unsupported_fields:
            raise ValueError(f"{type(self).__name__} ({task}) does not support request fields: {', '.join(sorted(unsupported_fields))}")
        if "negative_prompt" in request_data and not self.supports_negative_prompt():
            logger.warning(f"{type(self).__name__}: ignoring negative_prompt because CFG is disabled.")
            request_data.pop("negative_prompt")
        return self.create_input_info(request_data)

    def run_request(self, input_info):
        """Run a request that has already passed request preparation."""
        self._outputs = []
        if input_info.seed is not None:
            seed_all(input_info.seed)
        return self.run_pipeline(input_info)

    def get_output_extension(self, input_info):
        if input_info.task in ("t2i", "i2i", "ti2i") or (input_info.task == "sr" and input_info.image_path and not input_info.video_path):
            return ".png"
        return ".mp4"

    def record_output(self, output_type, path=None):
        """Register a saved artifact, or an image returned in memory."""
        index = sum(output.type == output_type for output in self._outputs)
        name = "actions" if output_type == "action" else output_type
        if index:
            name = f"{name}_{index}"
        self._outputs.append(Output(name, output_type, str(Path(path).resolve()) if path is not None else None))

    def get_outputs(self, input_info, result):
        """Single-file runners reuse their result keys; multi-file runners register paths."""
        if self._outputs:
            return self._outputs
        if isinstance(result, dict):
            for output_type, keys in (("image", ("images", "image")), ("video", ("video",)), ("action", ("actions", "action"))):
                if not any(key in result for key in keys):
                    continue
                if output_type == "video" and input_info.task == "sr" and input_info.image_path and not input_info.video_path:
                    output_type = "image"
                if not input_info.return_result_tensor and input_info.save_result_path and Path(input_info.save_result_path).is_file():
                    self.record_output(output_type, input_info.save_result_path)
                    break
                if any(result.get(key) is not None for key in keys):
                    self.record_output(output_type)
        return self._outputs

    def set_reuse(self, reuse, reuse_prefix_segments=0):
        if reuse and not self.enable_reuse:
            raise ValueError(f"This {type(self).__name__} service does not enable reuse")
        if reuse and self.config.get("disagg_mode"):
            raise NotImplementedError(f"{type(self).__name__} reuse does not support disaggregated inference")
        if reuse_prefix_segments and not reuse:
            raise ValueError("reuse_prefix_segments requires reuse=true")
        if reuse:
            self.check_reuse_support()
        if reuse_prefix_segments:
            self.check_segment_reuse_support()
        self.reuse = reuse
        self.reuse_prefix_segments = reuse_prefix_segments

    def check_reuse_support(self):
        raise NotImplementedError(f"{type(self).__name__} does not support reuse")

    def check_segment_reuse_support(self):
        raise NotImplementedError(f"{type(self).__name__} does not support segment reuse")

    def _maybe_freeze_gc(self):
        """Move the steady-state object graph into the GC's permanent generation once."""
        if getattr(self, "_gc_frozen", False):
            return
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self._gc_frozen = True
            logger.info("[GC] skip gc.freeze(): lazy_load/unload_modules rebuilds the model each request")
            return
        # Collect before freezing. gc.freeze() merges everything currently tracked into the
        # permanent generation *without* collecting first, so any uncollected cyclic garbage
        # sitting in the generations right now would be pinned there forever (a leak) and would
        # bloat the permanent set, weakening the win. Sweeping it first means only the genuinely
        # live steady-state graph gets frozen.
        collected = gc.collect()
        n = len(gc.get_objects())
        gc.freeze()
        self._gc_frozen = True
        logger.info(f"[GC] gc.collect() reclaimed {collected} objects; gc.freeze() moved ~{n} live tracked objects out of future GC walks")

    def load_transformer(self):
        """Load transformer model

        Returns:
            Loaded transformer model instance
        """
        pass

    def load_text_encoder(self):
        """Load text encoder

        Returns:
            Text encoder instance or list of text encoder instances
        """
        pass

    def load_image_encoder(self):
        """Load image encoder

        Returns:
            Image encoder instance or None if not needed
        """
        pass

    def load_vae(self):
        """Load VAE encoder and decoder

        Returns:
            Tuple[vae_encoder, vae_decoder]: VAE encoder and decoder instances
        """
        return None, None

    def run_image_encoder(self, img):
        """Run image encoder

        Args:
            img: Input image

        Returns:
            Image encoding result
        """
        pass

    def run_vae_encoder(self, img):
        """Run VAE encoder

        Args:
            img: Input image

        Returns:
            Tuple of VAE encoding result and additional parameters
        """
        pass

    def run_text_encoder(self, prompt, img):
        """Run text encoder

        Args:
            prompt: Input text prompt
            img: Optional input image (for some models)

        Returns:
            Text encoding result
        """
        pass

    def get_encoder_output_i2v(self, clip_encoder_out, vae_encoder_out, text_encoder_output, img):
        """Combine encoder outputs for i2v task

        Args:
            clip_encoder_out: CLIP encoder output
            vae_encoder_out: VAE encoder output
            text_encoder_output: Text encoder output
            img: Original image

        Returns:
            Combined encoder output dictionary
        """
        pass

    def init_scheduler(self):
        """Initialize scheduler."""
        if self.config.get("disagg_mode") == "decode":
            from lightx2v.models.schedulers.scheduler import NullScheduler

            self.scheduler = NullScheduler()

    def load_vae_decoder(self):
        """Load VAE decoder

        Default implementation: get decoder from load_vae method
        Subclasses can override this method to provide different loading logic

        Returns:
            VAE decoder instance
        """
        if not hasattr(self, "vae_decoder") or self.vae_decoder is None:
            _, self.vae_decoder = self.load_vae()
        return self.vae_decoder

    def get_video_segment_num(self):
        self.video_segment_num = 1

    def init_run(self):
        pass

    def init_run_segment(self, segment_idx):
        self.segment_idx = segment_idx

    def run_segment(self, segment_idx=0):
        pass

    def end_run_segment(self, segment_idx=None):
        self.gen_video_final = self.gen_video

    def end_run(self):
        pass

    def compute_usage(self, prompt: str, size: list[int], has_input_image: bool = False) -> dict | None:
        """Compute token usage for the current generation.

        Returns a dict with fields matching the OpenAI Usage schema, or None if
        the runner cannot compute usage.
        """
        try:
            stride_h, stride_w = self._get_spatial_stride()
            patch_h, patch_w = self._get_spatial_patch()

            text_tokens = self._get_text_token_count(prompt)

            output_image_tokens = 0
            if size and len(size) >= 2:
                h, w = size[0], size[1]
                patched_h = max(1, h // stride_h // patch_h)
                patched_w = max(1, w // stride_w // patch_w)
                output_image_tokens = patched_h * patched_w

            input_image_tokens = output_image_tokens if has_input_image else 0
            output_tokens = output_image_tokens

            return {
                "input_tokens": text_tokens + input_image_tokens,
                "input_tokens_details": {"image_tokens": input_image_tokens, "text_tokens": text_tokens},
                "output_tokens": output_tokens,
                "total_tokens": text_tokens + input_image_tokens + output_tokens,
                "output_tokens_details": {"image_tokens": output_image_tokens, "text_tokens": 0},
            }
        except Exception:
            return None

    def _get_spatial_stride(self) -> tuple[int, int]:
        vae_stride = self.config.get("vae_stride")
        if vae_stride and len(vae_stride) >= 3:
            return vae_stride[1], vae_stride[2]
        vae_scale_factor = self.config.get("vae_scale_factor")
        if vae_scale_factor:
            sf = int(vae_scale_factor)
            return sf, sf
        return 8, 8

    def _get_spatial_patch(self) -> tuple[int, int]:
        patch_size = self.config.get("patch_size")
        if patch_size:
            if isinstance(patch_size, (list, tuple)):
                if len(patch_size) >= 3:
                    return patch_size[1], patch_size[2]
                return int(patch_size[0]), int(patch_size[0])
            return int(patch_size), int(patch_size)
        return 2, 2

    def _get_text_token_count(self, prompt: str) -> int:
        try:
            text_encoders = getattr(self, "text_encoders", None)
            if text_encoders and len(text_encoders) > 0:
                tokenizer = getattr(text_encoders[0], "tokenizer", None)
                if tokenizer:
                    return len(tokenizer.encode(prompt))
        except Exception:
            pass

        try:
            tokenizer = getattr(self, "tokenizer", None)
            if tokenizer:
                return len(tokenizer.encode(prompt))
        except Exception:
            pass

        try:
            model = getattr(self, "model", None)
            if model:
                tokenizer = getattr(model, "tokenizer", None)
                if tokenizer:
                    return len(tokenizer.encode(prompt))
        except Exception:
            pass

        return 0

    def check_stop(self):
        """Check if the stop signal is received"""

        rank, world_size = 0, 1
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        stop_rank = int(os.getenv("WORKER_RANK", "0")) % world_size  # same as worker hub target_rank
        pause_rank = int(os.getenv("READER_RANK", "0")) % world_size  # same as va_reader target_rank

        stopped, paused = 0, 0
        if rank == stop_rank and hasattr(self, "stop_signal") and self.stop_signal:
            stopped = 1
        if rank == pause_rank and hasattr(self, "pause_signal") and self.pause_signal:
            paused = 1

        if world_size > 1:
            if rank == stop_rank:
                t1 = torch.tensor([stopped], dtype=torch.int32).to(device=AI_DEVICE)
            else:
                t1 = torch.zeros(1, dtype=torch.int32, device=AI_DEVICE)
            if rank == pause_rank:
                t2 = torch.tensor([paused], dtype=torch.int32).to(device=AI_DEVICE)
            else:
                t2 = torch.zeros(1, dtype=torch.int32, device=AI_DEVICE)
            dist.broadcast(t1, src=stop_rank)
            dist.broadcast(t2, src=pause_rank)
            stopped = t1.item()
            paused = t2.item()

        if stopped == 1:
            try:
                self.end_run()
            except Exception as e:
                print(f"end_run failed: {e}")
            raise Exception(f"find rank: {rank} stop_signal, stop running, it's an expected behavior")
        if paused == 1:
            raise Exception(f"find rank: {rank} pause_signal, pause running, it's an expected behavior")
