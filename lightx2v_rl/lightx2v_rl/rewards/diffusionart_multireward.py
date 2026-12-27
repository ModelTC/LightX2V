"""One-image HTTP adapter for the pinned DiffusionART composite scorer."""

import os
import sys
from pathlib import Path

import torch
import yaml

from .common import DIFFUSIONART_REWARD_SCALES, GENEVAL_DIAGNOSTICS, PICKSCORE_METRIC, PROTOCOL_VERSION


class DiffusionARTRewardEngine:
    def __init__(self, root, *, device, pickscore_only=False):
        self.root = root
        self.device = torch.device(device)
        self.scorer = None
        self.pickscore_only = pickscore_only

    def load(self):
        source = Path(os.environ.get("LIGHTX2V_DIFFUSIONART_SOURCE", self.root / "diffusionart-src")).resolve()
        recipe_path = source / "configs/paper/image/sd3_multireward_rewards.yaml"
        if not (source / "src/visual_rl/rewards/image_factory.py").is_file() or not recipe_path.is_file():
            raise FileNotFoundError(f"Missing pinned DiffusionART checkout: {source}")
        sys.path.insert(0, str(source / "src"))
        from visual_rl.config import Reward
        from visual_rl.rewards.image_factory import load_image_reward

        recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))["reward"]
        components = recipe["options"]["components"]
        pickscore = components[PICKSCORE_METRIC]
        pickscore["checkpoint"] = str(self.root / "PickScore_v1")
        pickscore["options"]["processor"] = str(self.root / "PickScore-processor")
        if self.pickscore_only:
            recipe["weights"] = {PICKSCORE_METRIC: 1.0}
            for key in ("components", "fixed_statistics"):
                recipe["options"][key] = {PICKSCORE_METRIC: recipe["options"][key][PICKSCORE_METRIC]}
            self.scorer = load_image_reward(Reward(**recipe), device=self.device)
            return

        manifest = Path(os.environ.get("GENEVAL_MANIFEST", self.root / "geneval/manifest.json")).resolve()
        if not manifest.is_file():
            raise FileNotFoundError(f"Missing GenEval detector bundle manifest: {manifest}")
        interpreter = os.environ.get("GENEVAL_PYTHON")
        if not interpreter or not Path(interpreter).is_file():
            raise FileNotFoundError("Set GENEVAL_PYTHON to the interpreter in the GenEval detector environment")
        manifest_digest = os.environ.get("GENEVAL_MANIFEST_SHA256")
        if not manifest_digest:
            from hashlib import sha256

            manifest_digest = sha256(manifest.read_bytes()).hexdigest()
        geneval = components["geneval"]
        geneval["checkpoint"] = str(manifest)
        geneval["revision"] = manifest_digest
        geneval["options"]["worker_python"] = str(Path(interpreter).absolute())
        clipscore = components["clipscore"]
        clipscore["checkpoint"] = clipscore["options"]["processor"] = str(self.root / "clip-vit-large-patch14")
        components["hpsv2"]["checkpoint"] = str(self.root / "hpsv2.1/HPS_v2.1_compressed.pt")
        self.scorer = load_image_reward(Reward(**recipe), device=self.device)

    def health(self):
        return {
            "version": PROTOCOL_VERSION,
            "status": "ready",
            "metrics": [PICKSCORE_METRIC] if self.pickscore_only else [*DIFFUSIONART_REWARD_SCALES, *GENEVAL_DIAGNOSTICS],
        }

    def score(self, video, prompt, metrics, source_fps, hps_iteration, annotations, evaluation):
        if len(video) != 1:
            raise ValueError("DiffusionART scoring requires one image")
        if set(metrics) - set(self.health()["metrics"]):
            raise ValueError("Unsupported DiffusionART scorer metrics")
        pixels = video if video.dtype == torch.float32 else video.float() / 255
        if "geneval" not in metrics and not set(metrics).intersection(GENEVAL_DIAGNOSTICS):
            scores = {}
            for name in metrics:
                component = "hpsv2" if name == "hpsv2_1" else name
                result = self.scorer.scorers[component](pixels, [prompt], microbatch=1)
                scores[name] = result.raw[component].item()
            return scores
        if annotations is None:
            raise ValueError("GenEval scoring requires annotations")
        geneval_only = not set(metrics).difference(("geneval", *GENEVAL_DIAGNOSTICS))
        scorer = self.scorer.scorers["geneval"] if geneval_only else self.scorer
        result = scorer(pixels, [prompt], microbatch=1, metadata=[annotations], evaluation=evaluation)
        scores = {name: value.item() for name, value in result.raw.items()}
        if "hpsv2" in scores:
            scores["hpsv2_1"] = scores.pop("hpsv2")
        for name in GENEVAL_DIAGNOSTICS:
            if name in metrics:
                scores[name] = result.diagnostics[name.replace("geneval_", "geneval/", 1)].item()
        return {name: scores[name] for name in metrics}
