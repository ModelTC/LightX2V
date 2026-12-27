import os
from importlib import import_module
from pathlib import Path

import torch
from loguru import logger

from lightx2v.models.networks.hymotion.export.motion import export_motion
from lightx2v.models.networks.hymotion.model import HYMotionModel
from lightx2v.models.networks.hymotion.weights.loader import motion_assets_path
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE

from .inputs import random_seeds, read_batch, save_batch_results, validate_inputs


@RUNNER_REGISTER("hymotion")
class HYMotionRunner(BaseRunner):
    def init_modules(self):
        self.model = HYMotionModel(self.config, torch.device(AI_DEVICE))
        template = self.config.get("fbx_template_path") or os.getenv("HYMOTION_FBX_TEMPLATE_PATH") or motion_assets_path(self.config) / "wooden_models/boy_Rigging_smplx_tex.fbx"
        self.fbx_template = Path(template).expanduser()
        try:
            import_module("fbx")
            self.fbx_available = self.fbx_template.is_file()
        except ImportError:
            self.fbx_available = False

    def _init_prompt_rewriter(self, input_info):
        from lightx2v.models.networks.hymotion.infer.prompt import PromptRewriter
        from lightx2v.models.networks.hymotion.weights.prompt import PromptWeights

        model_path = (
            input_info.prompt_engineering_model_path
            or self.config.get("prompt_engineering_model_path")
            or os.getenv("HYMOTION_PROMPT_MODEL_PATH")
            or str(Path(self.config["model_path"]) / "Text2MotionPrompter")
        )
        self.prompt_rewriter = PromptRewriter(PromptWeights(model_path, self.model.device))

    def _prepare_prompt(self, task, input_info):
        prompt, duration = task["prompt"], task["duration"]
        if self.prompt_rewriter is None:
            return prompt, duration
        estimated_duration, rewritten_text = self.prompt_rewriter.rewrite_prompt_and_infer_time(prompt)
        if not input_info.disable_rewrite:
            prompt = rewritten_text
        if not input_info.disable_duration_est:
            duration = estimated_duration
        return prompt, duration

    def _generate_motion(self, task, input_info):
        original_text = task["prompt"]
        prompt, duration = self._prepare_prompt(task, input_info)
        frames = int(round(duration * self.model.weights.output_mesh_fps))
        result = self.model.generate(prompt, task["seeds"], frames, self.config.get("infer_steps"), self.config.get("cfg_scale"), input_info.use_special_game_feat)
        exported = export_motion(result, prompt, original_text, task["output_dir"], task["output_filename"], input_info.output_format, self.fbx_template, self.fbx_available)
        return dict(exported, text=original_text, rewritten_text=prompt, duration=duration, seeds=task["seeds"])

    def create_input_info(self, request_data):
        info = super().create_input_info(request_data)
        batch = info.input_text_dir is not None
        if info.num_seeds is None:
            info.num_seeds = 4 if batch else 1
        info.disable_rewrite = not batch if info.disable_rewrite is None else info.disable_rewrite
        info.disable_duration_est = not batch if info.disable_duration_est is None else info.disable_duration_est
        validate_inputs(info)
        return info

    @torch.inference_mode()
    def run_pipeline(self, input_info):
        self.prompt_rewriter = None
        if not input_info.disable_rewrite or not input_info.disable_duration_est:
            self._init_prompt_rewriter(input_info)

        saved = Path(input_info.save_result_path) if input_info.save_result_path else None
        count, seeds = input_info.num_seeds, input_info.seeds
        if input_info.input_text_dir is None:
            output_dir = saved.parent if saved else Path(input_info.output_dir or "output/gradio")
            output_filename = input_info.output_filename or (saved.stem if saved else None)
            duration = input_info.duration if input_info.duration is not None else input_info.num_frames / self.model.weights.output_mesh_fps
            if seeds is None:
                seeds = [input_info.seed] if count == 1 else random_seeds(count)
            task = dict(prompt=input_info.prompt, duration=duration, seeds=seeds, output_dir=output_dir, output_filename=output_filename)
            return self._generate_motion(task, input_info)

        output_dir = saved.with_suffix("") if saved else Path(input_info.output_dir or "output/local_infer")
        results = []
        for path, tasks in read_batch(input_info.input_text_dir, output_dir, count, seeds):
            row = dict(input_file=str(path), basename=path.name.split(".")[0], total=len(tasks), success=0, failed=0, details=[], saved_files=[])
            for index, task in enumerate(tasks):
                try:
                    result = self._generate_motion(task, input_info)
                    row["success"] += 1
                    files = result["fbx_files"] + result["npz_files"] + [result["metadata_path"]]
                    row["saved_files"].extend(files)
                    row["details"].append(
                        dict(
                            formatted_idx=task["output_filename"],
                            status="success",
                            text=result["text"],
                            rewritten_text=result["rewritten_text"],
                            duration=result["duration"],
                            seeds=result["seeds"],
                            file_or_html=files,
                        )
                    )
                except Exception as error:
                    logger.exception("HY-Motion input task failed")
                    row["failed"] += 1
                    row["details"].append(dict(task_index=index, error=str(error), status="failed"))
            results.append(row)
        reports = save_batch_results(results, output_dir)
        return dict(results=results, summary_files=list(reports))
