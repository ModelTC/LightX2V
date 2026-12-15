"""LightX2V scorers behind verl-omni's native reward worker contract."""

import asyncio
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

from lightx2v_rl.paths import REPOSITORY_ROOT, repository_path
from lightx2v_rl.rewards import client, image_client, unifiedreward
from lightx2v_rl.rewards.assets import DEFAULT_ASSETS_ROOT
from lightx2v_rl.rewards.common import DEFAULT_IMAGE_HPS_METRIC, DEFAULT_WEIGHTS, HPSV3_PLUS_PLUS_METRIC, HPS_MODELS
from lightx2v_rl.rewards.native_process import RewardProcess
from lightx2v_rl.rewards.server import MODEL_METRICS


def local_video_models(metrics):
    return [name for name, group in MODEL_METRICS.items() if set(metrics).intersection(group)]


def local_models(task, settings):
    if task == "video":
        return local_video_models(settings.get("weights") or DEFAULT_WEIGHTS), False
    models = []
    if settings.get("hps_weight"):
        models.append(HPS_MODELS[settings.get("hps_metric", DEFAULT_IMAGE_HPS_METRIC)])
    if settings.get("pickscore_weight"):
        models.append("pickscore")
    judge = bool(settings.get("unifiedreward_weight") and settings.get("unifiedreward_backend", "local") == "local")
    return models, judge


class NativeVisualReward:
    """Own compatible scorer processes and offload weights between scoring phases."""

    supports_cpu_offload = True

    def __init__(
        self,
        *,
        device,
        task,
        settings,
        assets_root=None,
        reward_python=None,
        hpsv3_plus_plus_python=None,
        unifiedreward_python=None,
        unifiedreward_model=None,
    ):
        self.task = task
        self.settings = dict(settings)
        self.options = dict(settings)
        self.visual = []
        self.judge = None
        models, needs_judge = local_models(task, settings)
        root = Path(repository_path(assets_root or os.environ.get("LIGHTX2V_RL_REWARD_ASSETS") or DEFAULT_ASSETS_ROOT))
        timeout = settings.get("timeout_seconds", 1800)
        self.processes = ExitStack()
        try:
            legacy = [name for name in models if name != HPSV3_PLUS_PLUS_METRIC]
            if legacy:
                python = reward_python or os.environ.get("LIGHTX2V_REWARD_PYTHON")
                if not python:
                    python = sys.executable if legacy == ["pickscore"] else REPOSITORY_ROOT / "lightx2v_rl/.venv-reward/bin/python"
                self._start_visual(python, legacy, device, root, timeout)
            if HPSV3_PLUS_PLUS_METRIC in models:
                python = hpsv3_plus_plus_python or os.environ.get("LIGHTX2V_HPSV3_PLUS_PLUS_PYTHON") or REPOSITORY_ROOT / "lightx2v_rl/.venv-hpsv3-plus-plus/bin/python"
                self._start_visual(python, [HPSV3_PLUS_PLUS_METRIC], device, root, timeout)
            if models and task == "image":
                self.options["local_visual"] = self.score_video
            if needs_judge:
                python = unifiedreward_python or os.environ.get("LIGHTX2V_UNIFIEDREWARD_PYTHON") or REPOSITORY_ROOT / "lightx2v_rl/.venv-unifiedreward/bin/python"
                model = unifiedreward_model or os.environ.get("LIGHTX2V_UNIFIEDREWARD_MODEL") or root / "unifiedreward"
                if not Path(model).is_dir() and model == root / "unifiedreward":
                    model = root / "UnifiedReward-Edit-qwen35-9b"
                self.judge = RewardProcess(
                    str(python),
                    {
                        "device": str(device),
                        "unifiedreward": repository_path(model),
                    },
                    timeout,
                )
                self.processes.callback(self.judge.close)
                self.options["local_unifiedreward"] = self.score_unifiedreward
            self.wake_up()
        except BaseException:
            self.close()
            raise

    def _start_visual(self, python, models, device, root, timeout):
        worker = RewardProcess(str(python), {"models": models, "device": str(device), "assets_root": str(root)}, timeout)
        self.processes.callback(worker.close)
        self.visual.append((set().union(*(MODEL_METRICS[name] for name in models)), worker))

    def wake_up(self):
        for _, worker in self.visual:
            worker.call("wake")
        if self.judge is not None:
            self.judge.call("wake")

    def sleep(self):
        for _, worker in self.visual:
            worker.call("sleep")
        if self.judge is not None:
            self.judge.call("sleep")

    def close(self):
        self.processes.close()

    def score_video(
        self,
        solution_image,
        prompt,
        extra_info,
        *,
        weights=None,
        aggregation="mean",
        source_fps=16.0,
        video_layout="TCHW",
        hps_iteration=0.0,
    ):
        weights = client.normalize_score_weights(weights)
        scores = {}
        for supported, worker in self.visual:
            requested = {name: weight for name, weight in weights.items() if name in supported}
            if requested:
                # Transport needs the metric names. Apply real weights once after merging workers.
                payload, _ = client._prepare_score_request(
                    solution_image,
                    prompt,
                    extra_info,
                    dict.fromkeys(requested, 1.0),
                    aggregation,
                    source_fps,
                    video_layout,
                    hps_iteration,
                )
                scores.update(worker.call("video", payload))
        return client.aggregate_scores(scores, weights, aggregation)

    def score_unifiedreward(self, task_type, prompt, image, references, *, max_tokens):
        payload = json.dumps([task_type, unifiedreward.build_request(task_type, prompt, image, references, max_tokens=max_tokens)])
        return self.judge.call("unifiedreward", payload.encode())

    def infer(self, data_source, solution_image, ground_truth, extra_info):
        if self.task == "image":
            return asyncio.run(image_client.compute_score(data_source, solution_image, ground_truth, extra_info, **self.options))
        settings = {key: self.settings[key] for key in ("weights", "aggregation", "source_fps", "video_layout", "hps_iteration") if key in self.settings}
        return self.score_video(solution_image, ground_truth, extra_info, **settings)


async def compute_score(data_source, solution_image, ground_truth, extra_info, *, reward_model):
    return await reward_model.infer(data_source, solution_image, ground_truth, extra_info)
