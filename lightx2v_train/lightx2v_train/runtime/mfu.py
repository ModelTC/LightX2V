"""Opt-in DiT training MFU. Count logical matmuls and time whole optimizer updates."""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v_train.runtime.backend import get_backend, get_device
from lightx2v_train.runtime.distributed import (
    barrier,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_world_size,
    is_distributed,
    is_main_process,
)
from lightx2v_train.runtime.mfu_capacity import resolve_capacities

WAN_METHODS = {"wan_t2v": "flow_matching", "wan22_t2v_a14b": "wan22_sft"}
HY15 = "hunyuan_video15_t2v"


def build_training_meter(trainer, current_iter):
    options = trainer.config.get("logging", {}).get("mfu") or {}
    if not isinstance(options, dict) or type(options.get("enabled", False)) is not bool:
        raise ValueError("Use a logging.mfu mapping with a boolean enabled flag.")
    if not options.get("enabled", False):
        return None
    name = trainer.model_config["name"]
    if name in WAN_METHODS:
        if trainer.trainer_name != WAN_METHODS[name] or trainer.train_type not in {"lora", "full"}:
            raise ValueError(f"Unsupported Wan MFU run: {name}/{trainer.trainer_name}/{trainer.train_type}")
    elif name == HY15:
        if trainer.trainer_name != "hunyuan_video15_sft" or trainer.train_type not in {"lora", "full"}:
            raise ValueError(f"Unsupported HunyuanVideo 1.5 MFU run: {trainer.trainer_name}/{trainer.train_type}")
    elif name not in {"longcat_image", "qwen_image", "z_image"} or trainer.trainer_name not in {"flow_matching", "z_image_sft"}:
        raise ValueError(f"Unsupported training MFU model/method: {name}/{trainer.trainer_name}")
    return TrainingMeter(trainer, current_iter, options)


def _global_totals(flops, samples, seconds):
    if not is_distributed():
        return flops, samples, seconds
    # The root DiT sees the global sequence before any SP slicing. Each SP
    # group thus contributes one copy, but all ranks participate in timing.
    if get_sequence_parallel_rank() != 0:
        flops = samples = 0
    device = get_device()
    # A long A14B window can exceed signed int64. Reduce radix digits exactly.
    high, low = divmod(flops, 1 << 32)
    counts = torch.tensor([high, low, samples], dtype=torch.int64, device=device)
    elapsed = torch.tensor(seconds, dtype=torch.float32, device=device)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    high, low, samples = counts.tolist()
    return (high << 32) + low, samples, elapsed.item()


class TrainingMeter:
    def __init__(self, trainer, current_iter, options):
        self.warmup = options.get("warmup_iters", 5)
        self.window = options.get("window_iters", 25)
        if type(self.warmup) is not int or self.warmup < 0 or type(self.window) is not int or self.window < 1:
            raise ValueError("MFU warmup_iters must be a nonnegative integer and window_iters a positive integer.")
        device = get_device()
        api = getattr(torch, device.type, None)
        name = api.get_device_name(device.index) if hasattr(api, "get_device_name") else device.type
        world = get_world_size()
        local = int(os.environ.get("LOCAL_WORLD_SIZE", world))
        self.hy15 = trainer.model_config["name"] == HY15
        self.video = self.hy15 or trainer.model_config["name"] in WAN_METHODS
        capacities = resolve_capacities(options, trainer.model_config["running_dtype"], name.strip(), world, local, wan=self.video)
        self.trainer = trainer
        self.dit = trainer.model.denoiser_module()
        self.estimate = trainer.model.build_training_flops_estimator()
        if self.video and type(options.get("time_dit", True)) is not bool:
            raise ValueError("Use a boolean for logging.mfu.time_dit.")
        self.event = getattr(api, "Event", None) if self.video and options.get("time_dit", True) else None
        self.events = []
        self.total_dit_seconds = 0.0
        self.output = Path(trainer.output_train_dir) if options.get("save_json", True) else None
        self.origin = current_iter
        self.ready_iter = current_iter + self.warmup
        self.started = None
        self.total_seconds = 0.0
        self.total_flops = self.total_samples = self.total_steps = 0
        self.info = {
            "formula": "dit_matmul_v1",
            "model": trainer.model_config["name"],
            "train_type": trainer.train_type,
            "lora_rank": trainer.lora_rank if trainer.train_type == "lora" else None,
            "dtype": trainer.model_config["running_dtype"],
            "backend": get_backend().name,
            "world_size": world,
            "local_world_size": local,
            "sp_size": get_sequence_parallel_world_size(),
            "grad_accum": trainer.gradient_accumulation_iters,
            "warmup_iters": self.warmup,
            "window_iters": self.window,
            **capacities,
        }
        if self.hy15:
            self.info.update(
                formula="hunyuan_video15_t2v_matmul_v1",
                transformer_version=trainer.model_config.get("transformer_version", "480p_t2v"),
                joint_attention_tokens="video+valid_qwen+valid_byt5",
                condition_projection_tokens="padded_qwen+byt5+image",
            )
        elif self.video:
            self.info.update(formula="wan_t2v_matmul_v1", expert=trainer.model_config.get("expert"), text_len=self.estimate.text_len)
        if is_main_process():
            logger.info("[MFU] source={} estimator={} config={}", __file__, self.estimate.__module__, self.info)
            if not capacities["peak_total_tflops"]:
                logger.warning("[MFU] No peak_tflops_per_device supplied. mfu_pct will be null.")
            if not capacities["measured_total_tflops"]:
                logger.warning("[MFU] No matching measurement for this device, precision and card count. measured_util_pct will be null.")
            if self.ready_iter >= trainer.max_train_iters:
                logger.warning("[MFU] No updates left after warmup. Lower logging.mfu.warmup_iters.")
        self.start_if_ready(current_iter)

    def start_if_ready(self, step):
        if self.started is not None or step < self.ready_iter or step >= self.trainer.max_train_iters:
            return
        self.window_start = step
        self.flops = self.samples = 0
        get_backend().synchronize()
        barrier()
        self.started = time.perf_counter()

    def _observe(self, module, args, kwargs):
        if self.hy15:
            # Keep the small text masks on device until the existing window fence.
            flops, samples = self.estimate(args, kwargs, defer_masks=True)
        else:
            flops, samples = self.estimate(args, kwargs)
        self.flops += flops
        self.samples += samples
        if self.event and not self._timing_forward:
            self._timing_forward = True
            begin, end = self.event(enable_timing=True), self.event(enable_timing=True)
            self.events.append((begin, end))
            begin.record()

    def after_backward(self):
        if self.events:
            self.events[-1][1].record()

    def _dit_seconds(self):
        # Read events after the existing window synchronization. Sum microsteps
        # locally, then take the slowest rank. No per-step host synchronization.
        if not self.event:
            return None
        seconds = sum(start.elapsed_time(end) for start, end in self.events) / 1000
        self.events.clear()
        if is_distributed():
            value = torch.tensor(seconds, device=get_device(), dtype=torch.float32)
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
            seconds = value.item()
        if not seconds > 0:
            raise RuntimeError("Invalid video DiT timing. Disable logging.mfu.time_dit on unsupported devices.")
        return seconds

    @contextmanager
    def capture(self):
        # Scope to the loss forward only: no validation or backward replay.
        if self.started is None:
            yield
            return
        before = self.samples
        self._timing_forward = False
        with self.dit.register_forward_pre_hook(self._observe, with_kwargs=True):
            yield
        if self.samples == before:
            raise RuntimeError("MFU observed no DiT forward. Check the model adapter and trainer.")

    def end_step(self, step, interrupted):
        if self.started is None:
            return
        steps = step - self.window_start
        final = step >= self.trainer.max_train_iters
        if steps < self.window and not final and not interrupted:
            return
        # Close the window before running validation or serializing a checkpoint.
        get_backend().synchronize()
        elapsed = time.perf_counter() - self.started
        self.started = None
        if self.hy15:
            self.flops += self.estimate.finish_joint_attention()
        flops, samples, elapsed = _global_totals(self.flops, self.samples, elapsed)
        dit_seconds = self._dit_seconds()
        if not is_main_process():
            return
        self.total_seconds += elapsed
        self.total_flops += flops
        self.total_samples += samples
        self.total_steps += steps
        if dit_seconds is not None:
            self.total_dit_seconds += dit_seconds
        row = self._metrics(step, steps, flops, samples, elapsed, dit_seconds)
        logger.info("[MFU] {}", json.dumps(row, sort_keys=True))
        if self.output:
            with (self.output / "mfu_metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            # Aggregate work and time directly, including a short last window.
            summary = self._metrics(step, self.total_steps, self.total_flops, self.total_samples, self.total_seconds, self.total_dit_seconds)
            path = self.output / "mfu_summary.json"
            temp = path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            temp.replace(path)

    def _metrics(self, step, steps, flops, samples, seconds, dit_seconds=None):
        if seconds <= 0 or flops <= 0 or samples <= 0:
            raise ValueError("MFU requires positive FLOPs, samples, and elapsed time.")
        rate = flops / seconds / 1e12
        per_card = rate / self.info["world_size"]
        nominal = self.info["nominal_total_tflops"]
        mfu = 100 * rate / nominal if nominal else None
        measured = self.info["measured_total_tflops"]
        row = {
            **self.info,
            "resume_iter": self.origin,
            "first_iter": step - steps + 1,
            "last_iter": step,
            "updates": steps,
            "global_samples": samples,
            "mean_global_batch": samples / steps,
            "global_train_flops": flops,
            "elapsed_s": seconds,
            "mean_iter_s": seconds / steps,
            ("videos_per_s" if self.video else "images_per_s"): samples / seconds,
            "tflops_total": rate,
            "tflops_per_device": per_card,
            "mfu_pct": mfu,
            "mfu_nominal_pct": mfu,
            "measured_util_pct": 100 * rate / measured if measured else None,
        }
        if self.video:
            row["flops_per_video"] = flops / samples
        if dit_seconds:
            dit_rate = flops / dit_seconds / 1e12
            row.update(
                dit_elapsed_s=dit_seconds,
                dit_mean_iter_s=dit_seconds / steps,
                dit_tflops_per_device=dit_rate / self.info["world_size"],
                dit_mfu_nominal_pct=100 * dit_rate / nominal if nominal else None,
                dit_measured_util_pct=100 * dit_rate / measured if measured else None,
            )
        return row
