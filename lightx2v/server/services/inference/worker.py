import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict

import torch
from loguru import logger

from lightx2v.models.runners.registry import RUNNER_MODULES
from lightx2v.utils.image_io import sync_image_format
from lightx2v.utils.parallel import init_parallel
from lightx2v.utils.set_config import build_startup_config

from .pipeline_image_encode import encode_pipeline_image


class TorchrunInferenceWorker:
    def __init__(self):
        from ..distributed_utils import DistributedManager

        self.rank = int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.runner = None
        self.dist_manager = DistributedManager()
        self.processing = False
        self.lora_dir = None
        self.current_lora_name = None
        self.current_lora_strength = None

    def init(self, args) -> bool:
        from lightx2v.models.runners.runner_factory import build_runner

        try:
            if self.world_size > 1:
                if not self.dist_manager.init_process_group():
                    raise RuntimeError("Failed to initialize distributed process group")
            else:
                self.dist_manager.rank = 0
                self.dist_manager.world_size = 1
                self.dist_manager.device = "cuda:0" if torch.cuda.is_available() else "cpu"
                self.dist_manager.is_initialized = False

            self.lora_dir = getattr(args, "lora_dir", None)
            if self.lora_dir:
                self.lora_dir = Path(self.lora_dir)
                if not self.lora_dir.exists():
                    logger.warning(f"LoRA directory does not exist: {self.lora_dir}")
                    self.lora_dir = None
                else:
                    logger.info(f"LoRA directory set to: {self.lora_dir}")

            startup_options = {
                "config_json": getattr(args, "config_json", None),
                "model_cls": args.model_cls,
                "model_variant": args.model_variant,
                "model_path": args.model_path,
                "task": args.task,
            }
            for name in RUNNER_MODULES[args.model_cls].startup_arguments:
                if getattr(args, name, None) is not None:
                    startup_options[name] = getattr(args, name)
            config = build_startup_config(startup_options)

            if config.get("parallel", False):
                init_parallel(config)

            if self.rank == 0:
                logger.info(f"Config:\n {config}")

            self.runner = build_runner(config)
            logger.info(f"Rank {self.rank}/{self.world_size - 1} initialization completed; supported tasks: {', '.join(self.runner.supported_tasks)}")

            return True

        except Exception as e:
            logger.exception(f"Rank {self.rank} initialization failed: {str(e)}")
            return False

    async def process_request(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        has_error = False
        error_msg = ""
        error_type = ""
        pipeline_return = None
        outputs = []
        usage = None
        task_id = task_data.get("task_id", "unknown")

        try:
            if self.world_size > 1 and self.rank == 0:
                task_data = self.dist_manager.broadcast_task_data(task_data)

            task_id = task_data.pop("task_id", "unknown")

            # Handle dynamic LoRA loading
            lora_name = task_data.pop("lora_name", None)
            lora_strength = task_data.pop("lora_strength", 1.0)
            reuse = task_data.pop("reuse", False)
            reuse_prefix_segments = task_data.pop("reuse_prefix_segments", 0)
            output_dir = Path(task_data.pop("_output_dir"))
            memory_result = task_data.pop("_prefer_memory_result", False)

            input_info = self.runner.prepare_request(task_data)
            input_info.return_result_tensor = memory_result
            output_path = Path(input_info.save_result_path or output_dir / "result")
            if not output_path.is_absolute():
                output_path = output_dir / output_path
            if not output_path.suffix:
                output_path = output_path.with_suffix(self.runner.get_output_extension(input_info))
            if memory_result:
                image_format = sync_image_format(input_info.save_result_path)
            else:
                output_path.parent.mkdir(parents=True, exist_ok=True)
            input_info.save_result_path = str(output_path)
            if self.lora_dir:
                self.switch_lora(lora_name, lora_strength)

            self.runner.set_reuse(reuse, reuse_prefix_segments)
            pipeline_return = self.runner.run_request(input_info)

            await asyncio.sleep(0)

        except Exception as e:
            has_error = True
            error_msg = str(e)
            error_type = type(e).__name__
            logger.exception(f"Rank {self.rank} inference failed: {error_msg}")

        if self.world_size > 1:
            self.dist_manager.barrier()

        if self.rank == 0 and not has_error:
            try:
                outputs = self.runner.get_outputs(input_info, pipeline_return)
                if memory_result:
                    for output in outputs:
                        if output.type != "image":
                            continue
                        started = time.perf_counter()
                        output.content = encode_pipeline_image(pipeline_return, image_format, getattr(input_info, "quality", None))
                        output.image_format = image_format
                        logger.info(f"Task {task_id} encoded {len(output.content)} bytes as {image_format} in {(time.perf_counter() - started) * 1000:.2f} ms")
                        usage = self.runner.compute_usage(
                            prompt=getattr(input_info, "prompt", ""),
                            size=getattr(input_info, "size", []),
                            has_input_image=bool(getattr(input_info, "image_path", None)),
                        )
                        break
            except Exception as e:
                has_error = True
                error_msg = str(e)
                error_type = type(e).__name__
                logger.exception(f"Collecting inference results failed: {error_msg}")

        if self.rank == 0:
            if has_error:
                return {
                    "task_id": task_id,
                    "status": "failed",
                    "error": error_msg,
                    "error_type": error_type,
                    "message": f"Inference failed: {error_msg}",
                }
            else:
                out: Dict[str, Any] = {
                    "task_id": task_id,
                    "status": "success",
                    "outputs": outputs,
                    "usage": usage,
                    "message": "Inference completed",
                }
                return out
        else:
            return None

    def switch_lora(self, lora_name: str, lora_strength: float):
        if (lora_name is not None or self.current_lora_name is not None) and self.runner.config.get("lora_mode", "merge") not in ("separate", "consumer"):
            raise ValueError("Request-time LoRA switching requires lora_mode='separate' or 'consumer'")
        try:
            if lora_name is None:
                if self.current_lora_name is not None:
                    logger.info(f"Removing LoRA: {self.current_lora_name}")
                    if hasattr(self.runner.model, "_remove_lora"):
                        self.runner.model._remove_lora()
                    self.current_lora_name = None
                    if hasattr(self, "current_lora_strength"):
                        del self.current_lora_strength
                return

            current_strength = getattr(self, "current_lora_strength", None)

            if lora_name != self.current_lora_name or lora_strength != current_strength:
                lora_path = self._lora_path(lora_name)
                if lora_path is None:
                    logger.warning(f"LoRA file not found for: {lora_name}")
                    return

                logger.info(f"Applying LoRA: {lora_name} from {lora_path} with strength={lora_strength}")
                if hasattr(self.runner.model, "_update_lora"):
                    self.runner.model._update_lora(lora_path, lora_strength)
                    self.current_lora_name = lora_name
                    self.current_lora_strength = lora_strength
                    logger.info(f"LoRA applied successfully: {lora_name}")
                else:
                    logger.warning("Model does not support dynamic LoRA loading")

        except Exception as e:
            logger.error(f"Failed to handle LoRA switching: {e}")
            raise

    def _lora_path(self, lora_name: str) -> str:
        if not self.lora_dir:
            return None
        lora_file = self.lora_dir / lora_name
        if lora_file.exists():
            return str(lora_file)
        return None

    async def worker_loop(self):
        while True:
            task_data = None
            try:
                task_data = self.dist_manager.broadcast_task_data()
                if task_data is None:
                    logger.info(f"Rank {self.rank} received stop signal")
                    break

                await self.process_request(task_data)

            except Exception as e:
                error_str = str(e)
                if "Connection closed by peer" in error_str or "Connection reset by peer" in error_str:
                    logger.info(f"Rank {self.rank} detected master process shutdown, exiting worker loop")
                    break
                logger.error(f"Rank {self.rank} worker loop error: {error_str}")
                if self.world_size > 1 and task_data is not None:
                    try:
                        self.dist_manager.barrier()
                    except Exception as barrier_error:
                        logger.warning(f"Rank {self.rank} barrier failed, exiting: {barrier_error}")
                        break
                continue

    def cleanup(self):
        try:
            if self.runner is not None:
                self.runner.close()
        finally:
            self.dist_manager.cleanup()
