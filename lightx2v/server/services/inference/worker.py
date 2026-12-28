import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict

import torch
from loguru import logger

from lightx2v.models.runners.config import build_startup_config
from lightx2v.utils.image_io import sync_image_format
from lightx2v.utils.parallel import init_parallel, sync_rank_errors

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

            config = build_startup_config(
                {
                    "config_json": args.config_json,
                    "model_cls": args.model_cls,
                    "model_variant": args.model_variant,
                    "model_path": args.model_path,
                    "task": args.task,
                }
            )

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
        task_id = task_data["task_id"]
        try:
            if self.world_size > 1 and self.rank == 0:
                task_data = self.dist_manager.broadcast_task_data(task_data)

            # The output can be written by a different rank, e.g. the last PipeFusion stage.
            with sync_rank_errors("Inference"):
                del task_data["task_id"]
                lora_name = task_data.pop("lora_name", None)
                lora_strength = task_data.pop("lora_strength", 1.0)
                reuse = task_data.pop("reuse", False)
                reuse_prefix_segments = task_data.pop("reuse_prefix_segments", 0)
                output_dir = Path(task_data.pop("_output_dir"))
                memory_result = task_data.pop("_prefer_memory_result")

                input_info = self.runner.prepare_request(task_data)
                input_info.return_result_tensor = memory_result
                output_path = output_dir / (input_info.save_result_path or "result")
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
            if self.rank != 0:
                return None

            usage = None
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
            return {
                "task_id": task_id,
                "status": "success",
                "outputs": outputs,
                "usage": usage,
                "message": "Inference completed",
            }
        except Exception as exc:
            logger.exception(f"Rank {self.rank} inference failed: {exc}")
            if self.rank != 0:
                return None
            return {
                "task_id": task_id,
                "status": "failed",
                "error": str(exc),
                "error_type": type(exc).__name__,
                "message": f"Inference failed: {exc}",
            }

    def switch_lora(self, lora_name: str, lora_strength: float):
        if (lora_name is not None or self.current_lora_name is not None) and self.runner.config.get("lora_mode", "merge") not in ("separate", "consumer"):
            raise ValueError("Request-time LoRA switching requires lora_mode='separate' or 'consumer'")
        if lora_name is None:
            if self.current_lora_name is not None:
                logger.info(f"Removing LoRA: {self.current_lora_name}")
                if hasattr(self.runner.model, "_remove_lora"):
                    self.runner.model._remove_lora()
                self.current_lora_name = None
                self.current_lora_strength = None
            return

        if lora_name == self.current_lora_name and lora_strength == self.current_lora_strength:
            return

        lora_path = self.lora_dir / lora_name
        if not lora_path.exists():
            logger.warning(f"LoRA file not found for: {lora_name}")
            return
        if not hasattr(self.runner.model, "_update_lora"):
            logger.warning("Model does not support dynamic LoRA loading")
            return

        logger.info(f"Applying LoRA: {lora_name} from {lora_path} with strength={lora_strength}")
        self.runner.model._update_lora(str(lora_path), lora_strength)
        self.current_lora_name = lora_name
        self.current_lora_strength = lora_strength

    async def worker_loop(self):
        while True:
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

    def cleanup(self):
        try:
            if self.runner is not None:
                self.runner.close()
        finally:
            self.dist_manager.cleanup()
