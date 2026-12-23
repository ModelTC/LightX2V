import os
from importlib import import_module
from pathlib import Path

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.models.networks.hymotion.export.motion import export_motion
from lightx2v.models.networks.hymotion.model import HYMotionModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE

from .config import SUPPORTED_SETTINGS
from .inputs import random_seeds, read_batch, save_batch_results


@RUNNER_REGISTER("hymotion")
class HYMotionRunner(BaseRunner):
    def get_output_extension(self, input_info):
        return ".fbx" if input_info.output_format == "fbx" and self.fbx_available else ".npz"

    def get_outputs(self, input_info, result):
        if "html" in result and "html_path" not in result:
            metadata = Path(result["metadata_path"])
            path = metadata.with_name(metadata.name.removesuffix("_meta.json") + "_vis.html")
            path.write_text(result["html"], encoding="utf-8")
            result["html_path"] = str(path)
            self.record_output("html", path)
        return super().get_outputs(input_info, result)

    def init_modules(self):
        device = torch.device(AI_DEVICE)
        backend = getattr(torch, device.type)
        if GET_DTYPE() != torch.bfloat16:
            raise ValueError("HY-Motion requires DTYPE=BF16")
        is_bf16_supported = getattr(backend, "is_bf16_supported", None)
        if is_bf16_supported is not None and not is_bf16_supported():
            raise NotImplementedError("This inference implementation requires native BF16 support")
        if self.config.get("parallel") and (not self.config.get("cfg_parallel") or dist.get_world_size() != 2):
            raise ValueError("HY-Motion parallel inference requires two CFG ranks")
        if self.config.get("cpu_offload") and self.config.get("offload_granularity", "block") != "block":
            raise ValueError("HY-Motion offloads transformer blocks")
        if "enable_compile" in self.config:
            raise ValueError("Use use_compile to configure transformer compilation")
        for key in ("cpu_offload_numa", "seq_parallel", "tensor_parallel", "use_cuda_graph", "dit_quantized", "enable_reuse"):
            if self.config.get(key):
                raise NotImplementedError(f"{key} is not implemented for HY-Motion")
        for key, supported in SUPPORTED_SETTINGS.items():
            if self.config.get(key, supported) != supported:
                raise NotImplementedError(f"HY-Motion requires {key}={supported!r}")
        if "infer_steps" in self.config and (not isinstance(self.config["infer_steps"], int) or self.config["infer_steps"] < 1):
            raise ValueError("infer_steps must be a positive integer")
        self.model = HYMotionModel(self.config, device)
        self.primary = self.model.cfg_group is None or dist.get_rank(self.model.cfg_group) == 0
        assets = Path(self.config.get("motion_assets_path") or os.getenv("HYMOTION_ASSETS_PATH") or Path(self.config["model_path"]) / "assets")
        self.fbx_template = Path(self.config.get("fbx_template_path") or os.getenv("HYMOTION_FBX_TEMPLATE_PATH") or assets / "wooden_models/boy_Rigging_smplx_tex.fbx")
        try:
            import_module("fbx")
            self.fbx_available = self.fbx_template.is_file()
        except ImportError:
            self.fbx_available = False
        self.prompt_rewriter = None
        self._prompt_settings = None

    _WARMUP_PROMPTS = ("A person walks forward.",)

    def _prepare_warmup_inputs(self, warmup_index):
        return self.create_input_info({"task": "t2m", "prompt": self._WARMUP_PROMPTS[warmup_index]})

    @torch.inference_mode()
    def warmup(self):
        if not self.config.get("warmup", False):
            return
        with torch.random.fork_rng(devices=[getattr(torch, AI_DEVICE).current_device()], device_type=AI_DEVICE):
            request = self._prepare_warmup_inputs(0)
            self.model.generate(
                request.prompt, request.seeds or [request.seed], request.num_frames, steps=2, cfg_scale=self.config.get("cfg_scale"), use_special_game_feat=request.use_special_game_feat
            )

    def _shared_input(self, fn, *args):
        # Only rank zero reads user files, draws random seeds and calls the prompt rewriter.
        if self.model.cfg_group is None:
            return fn(*args)
        message = [None, None]
        if self.primary:
            try:
                message[0] = fn(*args)
            except Exception as error:
                message[1] = str(error)
        dist.broadcast_object_list(message, src=0, group=self.model.cfg_group)
        if message[1] is not None:
            raise RuntimeError(message[1])
        return message[0]

    def _prepare_prompt(self, task, input_info, disable_rewrite, disable_duration_est):
        prompt, duration = task["prompt"], task["duration"]
        if not disable_rewrite or not disable_duration_est:
            from lightx2v.models.networks.hymotion.infer.prompt import PromptRewriter
            from lightx2v.models.networks.hymotion.weights.prompt import PromptWeights

            if not isinstance(prompt, str):
                raise ValueError("Use TXT/JSON input files to rewrite and estimate each prompt separately")
            host = input_info.prompt_engineering_host or self.config.get("prompt_engineering_host") or os.getenv("HYMOTION_PROMPT_HOST")
            model_path = (
                input_info.prompt_engineering_model_path
                or self.config.get("prompt_engineering_model_path")
                or os.getenv("HYMOTION_PROMPT_MODEL_PATH")
                or str(Path(self.config["model_path"]) / "Text2MotionPrompter")
            )
            settings = (model_path, host)
            if self.prompt_rewriter is None or self._prompt_settings != settings:
                self.prompt_rewriter = None
                weights = None if host else PromptWeights(model_path, self.model.device)
                self.prompt_rewriter = PromptRewriter(weights, host)
                self._prompt_settings = settings
            estimated_duration, rewritten_text = self.prompt_rewriter.rewrite_prompt_and_infer_time(prompt)
            if not disable_rewrite:
                prompt = rewritten_text
            if not disable_duration_est:
                duration = estimated_duration
        return prompt, duration

    def _generate_motion(self, task, input_info, disable_rewrite, disable_duration_est):
        original_text = task["prompt"]
        prompt, duration = self._shared_input(self._prepare_prompt, task, input_info, disable_rewrite, disable_duration_est)
        frames = int(round(duration * self.model.weights.output_mesh_fps))
        result = self.model.generate(prompt, task["seeds"], frames, self.config.get("infer_steps"), self.config.get("cfg_scale"), input_info.use_special_game_feat)
        if not self.primary:
            return {}
        exported = export_motion(result, prompt, original_text, task["output_dir"], task["output_filename"], input_info.output_format, self.fbx_template, self.fbx_available)
        for path in exported["fbx_files"]:
            self.record_output("motion" if Path(path).suffix == ".fbx" else "text", path)
        for path in exported["npz_files"]:
            self.record_output("motion", path)
        self.record_output("metadata", exported["metadata_path"])
        return dict(exported, text=original_text, rewritten_text=prompt, duration=duration, seeds=task["seeds"])

    @torch.inference_mode()
    def run_pipeline(self, input_info):
        batch = input_info.input_text_dir is not None
        disable_rewrite = not batch if input_info.disable_rewrite is None else input_info.disable_rewrite
        disable_duration_est = not batch if input_info.disable_duration_est is None else input_info.disable_duration_est
        default_count = 4 if batch else 1
        count = default_count if input_info.num_seeds is None else input_info.num_seeds
        if count < 1 or input_info.output_format not in ("fbx", "dict"):
            raise ValueError("num_seeds must be positive and output_format must be fbx or dict")
        seeds = input_info.seeds
        if seeds is not None and (not seeds or any(not isinstance(seed, int) for seed in seeds)):
            raise ValueError("seeds must be a nonempty list of integers")
        saved = Path(input_info.save_result_path) if input_info.save_result_path else None
        if saved is not None and input_info.output_dir is not None:
            raise ValueError("Choose output_dir/output_filename or save_result_path")
        if input_info.output_dir is not None:
            output_dir = Path(input_info.output_dir)
        elif saved is not None:
            output_dir = saved.with_suffix("") if batch else saved.parent
        else:
            output_dir = Path("output/local_infer" if batch else "output/gradio")
        if not batch:
            duration = input_info.duration if input_info.duration is not None else input_info.num_frames / self.model.weights.output_mesh_fps
            if seeds is None:
                seeds = [input_info.seed] if count == 1 else self._shared_input(random_seeds, count)
            task = dict(
                prompt=input_info.prompt,
                duration=duration,
                seeds=seeds,
                output_dir=output_dir,
                output_filename=input_info.output_filename or (saved.stem if saved else None),
            )
            return self._generate_motion(task, input_info, disable_rewrite, disable_duration_est)
        if input_info.prompt:
            raise ValueError("Choose prompt or input_text_dir")
        if input_info.duration is not None or input_info.output_filename is not None:
            raise ValueError("Batch durations and output basenames come from the TXT/JSON entries")
        results = []
        for path, tasks in self._shared_input(read_batch, input_info.input_text_dir, output_dir, count, seeds):
            row = dict(input_file=str(path), basename=path.name.split(".")[0], total=len(tasks), success=0, failed=0, details=[], saved_files=[])
            for index, task in enumerate(tasks):
                try:
                    result = self._generate_motion(task, input_info, disable_rewrite, disable_duration_est)
                    if not self.primary:
                        continue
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
        if not self.primary:
            return {}
        reports = save_batch_results(results, output_dir)
        for path in reports:
            self.record_output("metadata", path)
        return dict(results=results, summary_files=list(reports))
