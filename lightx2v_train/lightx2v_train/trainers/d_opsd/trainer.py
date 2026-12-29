import time
from pathlib import Path

import torch
from loguru import logger

from lightx2v_train.model_capabilities import OPSDCapability
from lightx2v_train.runtime.checkpoint import parse_checkpoint_iteration
from lightx2v_train.runtime.distributed import get_world_size
from lightx2v_train.trainers.base import BaseTrainer
from lightx2v_train.utils.registry import TRAINER_REGISTER

from .checkpoint import _capture_rng, _restore_rng, _sampler, completed_checkpoints, restore_training_state, save_training_state
from .config import DOPSDConfig
from .ema import TeacherEMA
from .rollout import rollout


@TRAINER_REGISTER("d_opsd")
class DOPSDTrainer(BaseTrainer):
    """Single-rank, on-policy LoRA self-distillation with privileged teacher inputs."""

    required_capabilities = (*BaseTrainer.required_capabilities, OPSDCapability)

    def __init__(self, config):
        super().__init__(config)
        self.options = DOPSDConfig(**self.training_config.get("d_opsd", {}))
        if get_world_size() != 1 or self.train_type != "lora":
            raise ValueError("D-OPSD currently supports single-rank LoRA training only.")
        if self.gradient_accumulation_iters < 1 or self.max_train_iters < 1 or self.max_grad_norm <= 0:
            raise ValueError("Gradient accumulation, train iterations and gradient clipping must be positive.")
        unsupported = self._get_lora_config().keys() - {"rank", "alpha", "target_modules"}
        if unsupported:
            raise ValueError(f"Unsupported D-OPSD LoRA options: {sorted(unsupported)}")
        self.resume_validation = False
        self.resume_path = config.get("resume", {}).get("path", None)
        self.start_iteration = 0
        if self.resume_path and self.auto_resume:
            raise ValueError("Select resume.path or resume.auto_resume, not both.")
        if self.save_every_iters < 0 or (self.save_total_limit is not None and self.save_total_limit < 0):
            raise ValueError("Checkpoint interval and retention must be non-negative.")
        if self.infer_every_iters:
            if self.infer_config["method"] != "d_opsd_image_infer" or self.infer_every_iters < 1:
                raise ValueError("D-OPSD validation requires d_opsd_image_infer and a positive interval.")
            if self.infer_config.get("num_inference_steps") != self.options.rollout_steps:
                raise ValueError("D-OPSD validation and training must use the same number of steps.")

    def _build_optimizer(self, params, optimizer_config=None):
        # Match the single-rank ZeRO-2 run: BF16 gradients and weights for the
        # forwards, FP32 masters and moments for AdamW. No teacher optimizer.
        self.masters = [torch.nn.Parameter(p.detach().float().clone()) for p in params]
        return super()._build_optimizer(self.masters, optimizer_config)

    def _resolve_resume(self):
        checkpoints = completed_checkpoints(self.output_train_dir)
        if not checkpoints:
            logger.info("[d_opsd] no complete checkpoint in {}, starting from step 0", self.output_train_dir)
            return None, 0
        latest = checkpoints[-1]
        return latest, parse_checkpoint_iteration(latest)

    def validation_due(self, iteration):
        return bool(self.infer_every_iters) and iteration % self.infer_every_iters == 0

    def validation_plan(self):
        # Replay a saved validation only for the same run, schedule and input selection.
        return {
            "train_dir": str(Path(self.output_train_dir).resolve()),
            "inference": self.infer_config,
            "data": self.config["data"]["val"],
        }

    def setup(self, resume_ckpt_path=None):
        path = resume_ckpt_path or self.resume_path
        if not path and self.auto_resume:
            path, _ = self._resolve_resume()
        if self.save_every_iters or path:
            _sampler(self.dataloader_train)
        super().setup()
        self.ops = self.model.ensure_capabilities().require(OPSDCapability)
        pairs = self.ops.adapter_pairs()
        students = [s for s, _ in pairs.values()]
        if not students or list(map(id, students)) != list(map(id, self.trainable_params)):
            raise RuntimeError("Exactly the student LoRA parameters must be trainable, in model order.")
        if any(t.requires_grad or t is s for s, t in pairs.values()):
            raise RuntimeError("Teacher adapters must be independent and frozen.")
        self.ema = TeacherEMA(pairs, self.options.ema_decay)
        if path:
            self.start_iteration = restore_training_state(self, path)

    def save_checkpoint(self, iteration, save_total_limit):
        return save_training_state(self, iteration, save_total_limit)

    @torch.no_grad()
    def _update(self):
        for student, master in zip(self.trainable_params, self.masters, strict=True):
            if student.grad is None:
                raise RuntimeError("Missing student gradient.")
            master.grad = student.grad.float()
            student.grad = None
        norm = torch.nn.utils.clip_grad_norm_(self.masters, self.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for student, master in zip(self.trainable_params, self.masters, strict=True):
            student.copy_(master)
        self.ema.update()
        self.lr_scheduler.step()
        return norm

    def run_inference(self, current_iter):
        # Even ImageDataset with zero prompt dropout consumes Python RNG.
        state = _capture_rng()
        try:
            super().run_inference(current_iter)
        except BaseException:
            # BaseTrainer restores training mode only on the success path.
            self._restore_trainable_model(self.model)
            raise
        finally:
            _restore_rng(state)

    def _batches(self):
        while True:
            yield from self.dataloader_train

    def train(self):
        try:
            self.setup()
            if not len(self.dataloader_train):
                raise ValueError("Empty D-OPSD training loader.")
            if self.infer_every_iters:
                self.inferencer.set_data(self.dataloader_val)
                if self.start_iteration == 0 or self.resume_validation:
                    self.run_inference(self.start_iteration)
            batches = self._batches()
            for iteration in range(self.start_iteration + 1, self.max_train_iters + 1):
                self.train_step(batches, iteration)
                if self.save_every_iters and (iteration % self.save_every_iters == 0 or iteration == self.max_train_iters):
                    self.save_checkpoint(iteration, self.save_total_limit)
                if self.validation_due(iteration):
                    self.run_inference(iteration)
        finally:
            self.finish_monitor()

    def train_step(self, batches, iteration):
        started = time.perf_counter()
        losses = []
        lr = self.optimizer.param_groups[0]["lr"]
        for _ in range(self.gradient_accumulation_iters):
            states = rollout(self.ops, next(batches), self.options.rollout_steps)
            if not torch.isfinite(states).all():
                raise FloatingPointError("Non-finite D-OPSD loss.")
            (states.mean() / self.gradient_accumulation_iters).backward()
            losses.append(states.detach())
        norm = self._update()
        values = torch.stack(losses)
        metrics = {
            "loss": values.mean().item(),
            "grad_norm": norm.item(),
            "ema_updates": self.ema.updates,
            "lr": lr,
            **{f"loss_state_{i}": value for i, value in enumerate(values.mean(0).tolist())},
        }
        metrics["seconds"] = time.perf_counter() - started
        if iteration == 1 or iteration % self.train_log_every_iters == 0 or iteration == self.max_train_iters:
            self.log_metrics({f"train/{name}": value for name, value in metrics.items()}, step=iteration)
            logger.info("[train] iter={}/{} loss={:.6f} grad_norm={:.6f} lr={:.8f}", iteration, self.max_train_iters, metrics["loss"], metrics["grad_norm"], lr)
        return metrics
