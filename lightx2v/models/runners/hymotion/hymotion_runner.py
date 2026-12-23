import os
from importlib import import_module
from pathlib import Path

import torch
from loguru import logger

from lightx2v.models.networks.hymotion.export.motion import export_motion
from lightx2v.models.networks.hymotion.model import HYMotionModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE

from .inputs import input_files, random_seeds, read_tasks, save_batch_results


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
        platform = os.getenv("PLATFORM", "cuda")
        devices = {"cuda": "cuda", "metax_cuda": "cuda", "cambricon_mlu": "mlu", "ascend_npu": "npu"}
        if platform not in devices:
            raise NotImplementedError(f"HY-Motion does not support PLATFORM={platform!r}")
        device = torch.device(AI_DEVICE)
        backend = getattr(torch, devices[platform], None)
        if device.type != devices[platform] or backend is None or not backend.is_available():
            raise RuntimeError(f"No available {devices[platform]} device for PLATFORM={platform!r}")
        if self.config.get("inference_dtype", "bf16") != "bf16" or GET_DTYPE() != torch.bfloat16:
            raise ValueError("These mixed-precision adapters require inference_dtype=bf16 and DTYPE=BF16")
        is_bf16_supported = getattr(backend, "is_bf16_supported", None)
        if is_bf16_supported is not None and not is_bf16_supported():
            raise NotImplementedError("This inference implementation requires native BF16 support")
        for key in ("parallel", "cpu_offload", "cpu_offload_numa", "seq_parallel", "cfg_parallel", "use_cuda_graph", "enable_compile", "dit_quantized", "enable_reuse"):
            if self.config.get(key):
                raise NotImplementedError(f"{key} is not implemented in these single-card adapters")
        if self.config.get("feature_caching", "NoCaching") != "NoCaching":
            raise NotImplementedError("Feature caching is not implemented")
        if self.config.get("dit_quant_scheme", "Default") != "Default":
            raise NotImplementedError("Only unquantized checkpoints are supported")
        for key, backend in {"attn_type": "torch_sdpa", "ln_norm_type": "torch"}.items():
            if self.config.get(key, backend) != backend:
                raise NotImplementedError(f"{key}={self.config[key]!r} has not been implemented or validated")
        if "infer_steps" in self.config and (not isinstance(self.config["infer_steps"], int) or self.config["infer_steps"] < 1):
            raise ValueError("infer_steps must be a positive integer")
        self.model = HYMotionModel(self.config, device)
        assets = Path(self.config.get("motion_assets_path") or os.getenv("HYMOTION_ASSETS_PATH") or Path(self.config["model_path"]) / "assets")
        self.fbx_template = Path(self.config.get("fbx_template_path") or os.getenv("HYMOTION_FBX_TEMPLATE_PATH") or assets / "wooden_models/boy_Rigging_smplx_tex.fbx")
        try:
            import_module("fbx")
            self.fbx_available = self.fbx_template.is_file()
        except ImportError:
            self.fbx_available = False
        self.prompt_rewriter = None
        self._prompt_settings = None

    def _generate_motion(self, task, input_info, disable_rewrite, disable_duration_est):
        prompt, duration = task["prompt"], task["duration"]
        original_text = prompt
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
        frames = int(round(duration * self.model.weights.output_mesh_fps))
        result = self.model.generate(prompt, task["seeds"], frames, self.config.get("infer_steps"), self.config.get("cfg_scale"), input_info.use_special_game_feat)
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
                seeds = [input_info.seed] if count == 1 else random_seeds(count)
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
        for path in input_files(input_info.input_text_dir):
            tasks = read_tasks(path, output_dir, count, seeds)
            row = dict(input_file=str(path), basename=path.name.split(".")[0], total=len(tasks), success=0, failed=0, details=[], saved_files=[])
            for index, task in enumerate(tasks):
                try:
                    result = self._generate_motion(task, input_info, disable_rewrite, disable_duration_est)
                    row["success"] += 1
                    row["saved_files"].extend(result["fbx_files"])
                    row["details"].append(
                        dict(
                            formatted_idx=task["output_filename"],
                            status="success",
                            text=result["text"],
                            rewritten_text=result["rewritten_text"],
                            duration=result["duration"],
                            seeds=result["seeds"],
                            file_or_html=result["fbx_files"],
                        )
                    )
                except Exception as error:
                    logger.exception("HY-Motion input task failed")
                    row["failed"] += 1
                    row["details"].append(dict(task_index=index, error=str(error), status="failed"))
            results.append(row)
        reports = save_batch_results(results, output_dir)
        for path in reports:
            self.record_output("metadata", path)
        return dict(results=results, summary_files=list(reports))
