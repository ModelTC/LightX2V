import json
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image
from loguru import logger

from lightx2v.models.runners.request_args import is_list_type

from ..media.audio import resolve_audio_path
from ..media.image import resolve_image_path
from .file_service import FileService
from .inference import DistributedInferenceService


class GenerationService:
    def __init__(self, file_service: FileService, inference_service: DistributedInferenceService):
        self.file_service = file_service
        self.inference_service = inference_service

    async def _resolve_image_path(self, image_path: str | list[str]) -> str | list[str]:
        if isinstance(image_path, list):
            return [await self._resolve_image_path(path) for path in image_path]
        if image_path.startswith("http"):
            return str(await self.file_service.download_image(image_path))
        return resolve_image_path(image_path, self.file_service.input_image_dir)

    def _pack_image_and_mask_as_dir(self, task_data: Dict[str, Any]) -> None:
        image_path = task_data.get("image_path", "")
        image_mask_path = task_data.get("image_mask_path", "")
        if not image_path or not image_mask_path:
            return

        multiple = isinstance(image_path, list)
        if multiple:
            if len(image_path) != 1:
                raise ValueError("Mask mode requires exactly one input image")
            image_path = image_path[0]
        image_file = Path(image_path)
        mask_file = Path(image_mask_path)
        if not image_file.exists() or not image_file.is_file():
            raise RuntimeError(f"Invalid image_path for mask mode: {image_path}")
        if not mask_file.exists() or not mask_file.is_file():
            raise RuntimeError(f"Invalid image_mask_path for mask mode: {image_mask_path}")

        image_pair_dir = self.file_service.input_image_dir / f"mask_pair_{uuid.uuid4().hex[:8]}"
        image_pair_dir.mkdir(parents=True, exist_ok=True)

        base_name = image_file.stem or "image"
        image_dst = image_pair_dir / f"{base_name}.png"
        mask_dst = image_pair_dir / f"{base_name}_mask.png"
        with Image.open(image_file) as image_obj:
            image_rgb = image_obj.convert("RGB")
            target_size = image_rgb.size
            image_rgb.save(image_dst)

        with Image.open(mask_file) as mask_obj:
            mask_rgb = mask_obj.convert("RGB")
            if mask_rgb.size != target_size:
                # Keep mask aligned with the reference image size for edit-mode latent shapes.
                mask_rgb = mask_rgb.resize(target_size, Image.NEAREST)
            mask_rgb.save(mask_dst)

        task_data["image_path"] = [str(image_pair_dir)] if multiple else str(image_pair_dir)
        task_data["image_mask_path"] = ""

    async def _resolve_audio_path(self, audio_path: str | list[str]) -> str | list[str]:
        if isinstance(audio_path, list):
            return [await self._resolve_audio_path(path) for path in audio_path]
        if audio_path.startswith("http"):
            return str(await self.file_service.download_audio(audio_path))
        return resolve_audio_path(audio_path, self.file_service.input_audio_dir)

    async def _process_talk_objects(self, talk_objects: list, task_data: Dict[str, Any], *, multiple=False) -> None:
        task_data["talk_objects"] = [{"audio": await self._resolve_audio_path(obj.audio), "mask": await self._resolve_image_path(obj.mask)} for obj in talk_objects]
        temp_path = self.file_service.cache_dir / uuid.uuid4().hex[:8]
        temp_path.mkdir(parents=True, exist_ok=True)
        task_data["audio_path"] = [str(temp_path)] if multiple else str(temp_path)
        with open(temp_path / "config.json", "w") as f:
            json.dump({"talk_objects": task_data["talk_objects"]}, f)

    def prepare_task_data(self, message):
        task_data = {field: getattr(message, field) for field in message.model_fields_set}
        task_data["task_id"] = message.task_id
        task_data["_output_dir"] = str((self.file_service.output_video_dir / uuid.uuid4().hex).resolve())
        task_data["_prefer_memory_result"] = message._prefer_memory_result
        if task_data.get("save_result_path"):
            task_data["save_result_path"] = str(self.file_service.get_output_path(task_data["save_result_path"]).resolve())
        return task_data

    async def generate_with_stop_event(self, message: Any, stop_event) -> Optional[dict]:
        try:
            task_data = self.prepare_task_data(message)

            if stop_event.is_set():
                logger.info(f"Task {message.task_id} cancelled before processing")
                return None

            if message.get("image_path"):
                task_data["image_path"] = await self._resolve_image_path(message.image_path)
                logger.info(f"Task {message.task_id} image path: {task_data.get('image_path')}")

            if message.get("last_frame_path"):
                task_data["last_frame_path"] = await self._resolve_image_path(message.last_frame_path)
                logger.info(f"Task {message.task_id} last frame path: {task_data.get('last_frame_path')}")

            reference_images = getattr(message, "ref_image_paths", None)
            if reference_images:
                task_data["ref_image_paths"] = await self._resolve_image_path(reference_images)
                logger.info(f"Task {message.task_id} reference image paths: {task_data['ref_image_paths']}")

            if task_data.get("reference_groups"):
                from lightx2v.models.networks.magi2.references import parse_group_paths

                groups = parse_group_paths(task_data["reference_groups"])
                for group in groups:
                    if "image_path" in group:
                        group["image_path"] = await self._resolve_image_path(group["image_path"])
                task_data["reference_groups"] = groups

            if hasattr(message, "image_mask_path") and message.image_mask_path:
                task_data["image_mask_path"] = await self._resolve_image_path(message.image_mask_path)
                logger.info(f"Task {message.task_id} image mask path: {task_data.get('image_mask_path')}")
                self._pack_image_and_mask_as_dir(task_data)
                logger.info(f"Task {message.task_id} packed image+mask dir: {task_data.get('image_path')}")

            if hasattr(message, "audio_path") and message.audio_path:
                task_data["audio_path"] = await self._resolve_audio_path(message.audio_path)
                logger.info(f"Task {message.task_id} audio path: {task_data.get('audio_path')}")

            if hasattr(message, "talk_objects") and message.talk_objects:
                audio_field = type(message).model_fields.get("audio_path")
                await self._process_talk_objects(message.talk_objects, task_data, multiple=audio_field is not None and is_list_type(audio_field.annotation))

            task_data.pop("image_mask_path", None)
            task_data.pop("talk_objects", None)
            task_data.pop("presigned_url", None)

            result = await self.inference_service.submit_task_async(task_data)

            if result is None:
                if stop_event.is_set():
                    logger.info(f"Task {message.task_id} cancelled during processing")
                    return None
                raise RuntimeError("Task processing failed")

            if result["status"] != "success":
                exc = RuntimeError(result.get("error", "Inference failed"))
                exc.original_error_type = result.get("error_type", "")
                raise exc

            outputs = result["outputs"]
            if not outputs:
                raise RuntimeError("The runner did not produce any downloadable outputs.")
            required = message._required_output
            matching = [output for output in outputs if required is None or output.type == required]
            if not matching:
                produced = ", ".join(sorted({output.type for output in outputs}))
                raise RuntimeError(f"This interface requires {required}; the task produced {produced}. Use /v1/tasks/ for other output types.")
            for output in outputs:
                if output.content is not None:
                    continue
                if output.path is None or not Path(output.path).is_file():
                    raise RuntimeError(f"The runner did not provide downloadable content for {output.name}.")
            result["save_result_path"] = matching[0].path
            return result

        except Exception as e:
            logger.exception(f"Task {message.task_id} processing failed: {str(e)}")
            raise
