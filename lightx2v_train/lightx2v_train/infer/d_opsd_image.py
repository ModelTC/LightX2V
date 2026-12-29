"""Online image comparisons, using the training model's exact OPSD transitions."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import torch
from PIL import Image
from loguru import logger

from lightx2v_train.model_capabilities import OPSDCapability
from lightx2v_train.runtime.distributed import get_world_size
from lightx2v_train.utils.registry import INFERENCER_REGISTER

from .image import ImageInferencer


@INFERENCER_REGISTER("d_opsd_image_infer")
class DOPSDImageInferencer(ImageInferencer):
    """Reuse the native sample loop for independent, same-noise image rollouts."""

    def __init__(self, config):
        super().__init__(config)
        cfg = self.infer_config
        if get_world_size() != 1 or not cfg.get("output_dir"):
            raise ValueError("D-OPSD image validation requires a single process and inference.output_dir.")
        if cfg.get("enable_cfg", True) or any(cfg.get(k) is not None for k in ("lora_config", "sigmas", "pcm_solver_steps")):
            raise ValueError("D-OPSD uses the live adapters and training schedule. Disable CFG and omit external LoRA and sigma overrides.")
        self.role = None

    def set_model(self, model):
        super().set_model(model)
        self.ops = model.ensure_capabilities().require(OPSDCapability)

    def set_data(self, dataloader_val):
        if dataloader_val is None or getattr(dataloader_val.dataset, "uses_cache_dataset", False):
            raise ValueError("D-OPSD requires a raw validation dataset with fixed prompts and reference images.")
        super().set_data(dataloader_val)
        if self.dataloader_val.dataset.prompt_dropout_rate:
            raise ValueError("D-OPSD validation requires prompt_dropout_rate=0.")

    def _load_infer_sample(self, index, prompt):
        if self.role == "teacher":
            sample = super()._load_infer_sample(index, prompt)
            sample["conditioning"]["role"] = self.role
            return sample
        record = self.dataloader_val.dataset.samples[index]
        return {
            "inputs": {},
            "conditioning": {"prompt": prompt, "role": self.role},
            "meta": {key: record[key] for key in ("target_width", "target_height")},
        }

    def _denoise_latent(self, latent, pos_cond, neg_cond, num_inference_steps, sample_index, sample_count):
        # Each role follows its own trajectory. Training, in contrast, queries
        # both models at the same visited student states.
        transitions = self.ops.build_schedule(latent, num_inference_steps)
        if len(transitions) != num_inference_steps:
            raise ValueError("Unexpected number of OPSD inference transitions.")
        for t, next_t in transitions:
            velocity = self.ops.predict_velocity(latent, t, pos_cond, self.role)
            latent = self.ops.step(latent, velocity, t, next_t)
        if not torch.isfinite(latent).all():
            raise FloatingPointError(f"Non-finite {self.role} validation latent at sample {sample_index}.")
        return latent

    def _run_role(self, role, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.role = role
        self.output_infer_dir = str(folder)
        logger.info("[d_opsd] validating role={}", role)
        return super().infer()

    def _manifest(self):
        entries = []
        hashes = {}
        for i, record in enumerate(self.dataloader_val.dataset.samples):
            if not record.get("target_image") or not record["prompt"] or record.get("source_images"):
                raise ValueError("Expected a fixed prompt and one target_image for every D-OPSD validation sample.")
            source = Path(record["target_image"])
            if source not in hashes:
                hashes[source] = hashlib.sha256(source.read_bytes()).hexdigest()
            extra = record.get("_original_record", {})
            entries.append(
                {
                    "file": f"{i:05d}.png",
                    "domain": extra.get("domain"),
                    "prompt": record["prompt"],
                    "prompt_zh": extra.get("prompt_zh"),
                    "seed": self.infer_config.get("seed", 42) + i,
                    "target_image": str(source),
                    "target_width": record["target_width"],
                    "target_height": record["target_height"],
                    "sha256": hashes[source],
                }
            )
        return {
            "model": self.config["model"],
            "num_inference_steps": self.infer_config["num_inference_steps"],
            "vae_tiling": self.infer_config.get("vae_tiling", False),
            "samples": entries,
        }

    def _ensure_references(self, manifest):
        # Check content, not just filenames, before reusing a previous run's fixed outputs.
        root = Path(self.infer_config["output_dir"])
        ref = root / "reference"
        if ref.exists():
            if json.loads((ref / "manifest.json").read_text()) != manifest:
                raise ValueError("D-OPSD validation inputs changed. Choose a fresh inference.output_dir.")
            for item in manifest["samples"]:
                for name in ("gt", "base"):
                    if not (ref / name / item["file"]).is_file():
                        raise FileNotFoundError(ref / name / item["file"])
            return
        with TemporaryDirectory(dir=root, prefix=".reference-") as tmp:
            staging = Path(tmp)
            (staging / "gt").mkdir()
            for i, item in enumerate(manifest["samples"]):
                # Save the actual resized and cropped teacher reference.
                pixels = self.dataloader_val.dataset[i]["inputs"]["target_pixel_values"]
                rgb = ((pixels.float() + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0)
                Image.fromarray(rgb.cpu().numpy()).save(staging / "gt" / item["file"])
            self._run_role("base", staging / "base")
            (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            staging.rename(ref)

    def _identity(self, manifest):
        # Equal iteration numbers alone cannot identify a replay of the same trajectory.
        digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
        training = self.config["training"]
        digest.update(str(Path(training["output_dir"]).resolve()).encode())
        digest.update(json.dumps(training.get("lora", {}), sort_keys=True).encode())
        digest.update(Path(self.output_infer_dir).name.encode())
        for name, pair in self.ops.adapter_pairs().items():
            digest.update(name.encode())
            for tensor in pair:
                digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
        return "d_opsd_validation-v2 " + digest.hexdigest()

    @torch.no_grad()
    def infer(self):
        original = self.output_infer_dir
        folder = Path(original)
        try:
            manifest = self._manifest()
            identity = self._identity(manifest)
            success = folder / "_SUCCESS"
            if folder.is_symlink() or success.is_symlink() or (any(folder.iterdir()) and (not success.is_file() or success.read_text().strip() != identity)):
                raise FileExistsError(f"Unrelated or legacy validation at {folder}. Use a fresh inference.output_dir.")
            self._ensure_references(manifest)
            roles = ("student", "teacher")
            paths = [folder / role / row["file"] for role in roles for row in manifest["samples"]]
            if success.exists():
                if all(path.is_file() and path.stat().st_size for path in paths):
                    logger.info("[d_opsd] reusing complete validation {}", folder)
                    return [str(path) for path in paths]
                # Preserve the damaged output for inspection, even if regeneration fails.
                archived = Path(mkdtemp(dir=folder.parent, prefix=".incomplete-")) / folder.name
                folder.rename(archived)
                logger.warning("[d_opsd] missing validation images, archived {}", archived)
            # BaseTrainer creates an empty iteration directory. Publish only after both roles finish.
            with TemporaryDirectory(dir=folder.parent, prefix=".validation-") as tmp:
                staging = Path(tmp)
                for role in roles:
                    self._run_role(role, staging / role)
                (staging / "_SUCCESS").write_text(identity + "\n")
                staging.rename(folder)
            return [str(path) for path in paths]
        finally:
            self.output_infer_dir = original
            self.role = None
