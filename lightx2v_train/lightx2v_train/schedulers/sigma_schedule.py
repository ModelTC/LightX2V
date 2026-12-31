"""CPU-generated training sigmas, indexed by optimizer step, microstep and DP rank."""

import hashlib
import json
from pathlib import Path

import torch
from loguru import logger
from torch.utils.data.distributed import DistributedSampler

from lightx2v_train.runtime.distributed import get_data_parallel_rank, get_data_parallel_world_size, is_main_process
from lightx2v_train.schedulers.flow_matching import RectifiedFlowMatchingScheduler


def resolve_sigma_config(config):
    """Resolve only the generation inputs. Leave worker-only paths and WORLD_SIZE to torchrun."""
    from omegaconf import OmegaConf

    raw = OmegaConf.create(config)
    data = raw.data.train
    paths = data.data_path
    return {
        "model": {"name": raw.model.name, "running_dtype": raw.model.running_dtype},
        "training": {"method": raw.training.method, "gradient_accumulation_iters": int(raw.training.gradient_accumulation_iters)},
        "data": {"train": {"data_path": list(paths) if OmegaConf.is_list(paths) else paths,
                           "name": data.name, "shuffle": data.get("shuffle", True), "drop_last": data.get("drop_last", False)}},
        "scheduler": OmegaConf.to_container(raw.scheduler, resolve=True),
    }


def _contract(config, dp_size, seed):
    train = config["data"]["train"]
    training = config["training"]
    scheduler = {k: v for k, v in config["scheduler"].items() if k != "sigma_schedule"}
    if config["model"]["name"] not in {"longcat_image", "qwen_image", "z_image"}:
        raise ValueError("Unsupported sigma schedule model.")
    if training["method"] not in {"flow_matching", "z_image_sft"} or train.get("name") != "cache_dataset":
        raise ValueError("Aligned sigma requires flow matching with cache_dataset.")
    if scheduler.get("timestep_distribution", "logitnormal") not in {"logitnormal", "uniform"}:
        raise ValueError("Aligned sigma supports logitnormal or uniform, matching the image SFT sampler.")
    accum = int(training["gradient_accumulation_iters"])
    if min(dp_size, accum) < 1 or not 0 <= seed < 2**63:
        raise ValueError("Invalid DP size, gradient accumulation or sigma seed.")
    paths = train["data_path"]
    paths = [paths] if isinstance(paths, (str, Path)) else paths
    manifest = hashlib.sha256()
    caches = []
    for path in map(Path, paths):
        data = path.read_bytes()
        audit_path = path.with_name("audit.json")
        if path.name == "cache_data.jsonl" and audit_path.is_file():
            audit = json.loads(audit_path.read_bytes())
            known = {"Z-Image": "z_image", "Qwen-Image-2512": "qwen_image", "LongCat-Image": "longcat_image"}
            model = known.get(audit.get("model"))
            if model and config["model"]["name"] != model:
                raise ValueError(f"Cache model {model} disagrees with config: {audit_path}")
            if audit.get("cache_data_sha256") and audit["cache_data_sha256"] != hashlib.sha256(data).hexdigest():
                raise ValueError(f"Stale cache audit for {path}")
        manifest.update(hashlib.sha256(data).digest())
        for line in data.splitlines():
            if line.strip():
                caches.append(path.parent / json.loads(line)["training_cache"])
    drop = bool(train.get("drop_last", False))
    if not caches or (drop and len(caches) < dp_size):
        raise ValueError("The manifest yields no training batches for this DP size.")
    meta = dict(version=1, model=config["model"]["name"], scheduler=scheduler, dp_size=dp_size, accum=accum,
                seed=seed, sampler_seed=0, shuffle=bool(train.get("shuffle", True)), drop_last=drop,
                manifest_sha256=manifest.hexdigest(), samples=len(caches))
    return meta, caches


def _digest(plan):
    h = hashlib.sha256(json.dumps(plan["meta"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    for key in ("latent_hw", "indices", "sigma"):
        h.update(plan[key].contiguous().numpy().tobytes())
    return h.hexdigest()


def generate_schedule(config, path, *, steps, dp_size, seed):
    """Use the actual image scheduler and sampler, independent of the per-host training seed."""
    if steps < 1:
        raise ValueError("steps must be positive")
    meta, caches = _contract(config, dp_size, seed)
    scheduler = RectifiedFlowMatchingScheduler(config, device="cpu")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    shapes = []
    for cache in caches:
        latent = torch.load(cache, map_location="meta", weights_only=True)["inputs"]["latents"]
        if latent.ndim not in (4, 5) or latent.shape[0] != 1:
            raise ValueError(f"Expected one image latent in {cache}, got {latent.shape}")
        shapes.append(tuple(latent.shape[-2:]))
    samplers = [DistributedSampler(caches, dp_size, rank, shuffle=meta["shuffle"], seed=meta["sampler_seed"],
                                   drop_last=meta["drop_last"]) for rank in range(dp_size)]
    rows = steps * meta["accum"]
    order = []
    for epoch in range((rows + len(samplers[0]) - 1) // len(samplers[0])):
        for sampler in samplers:
            sampler.set_epoch(epoch)
        order.extend(zip(*samplers))
    shape = (steps, meta["accum"], dp_size)
    indices = torch.tensor(order[:rows], dtype=torch.int32).view(shape)
    # Draw one scalar per sample, in a fixed order, so short runs are exact prefixes of long runs.
    sigma = torch.empty(indices.numel(), dtype=torch.float32)
    for i, index in enumerate(indices.flatten().tolist()):
        sigma[i] = scheduler.sample_timestep_or_sigma(latent_hw=shapes[index], generator=rng)[0]
    plan = dict(meta=meta, latent_hw=torch.tensor(shapes, dtype=torch.int32), indices=indices, sigma=sigma.view(shape))
    if not torch.isfinite(sigma).all():
        raise ValueError("Generated non-finite sigma.")
    plan["sha256"] = _digest(plan)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(plan, stream)
    return plan["sha256"]


def load_schedule(config, *, dp_size, steps):
    opt = config["scheduler"]["sigma_schedule"]
    path = Path(opt["path"]).expanduser()
    if not path.is_absolute() and config.get("config_path"):
        path = Path(config["config_path"]).parent / path
    plan = torch.load(path, map_location="cpu", weights_only=True)
    expected, _ = _contract(config, dp_size, int(opt.get("seed", 42)))
    meta = plan["meta"]
    if meta != expected:
        different = sorted(k for k in set(meta) | set(expected) if meta.get(k) != expected.get(k))
        raise ValueError(f"Sigma schedule mismatch ({', '.join(different)}): {path}")
    sigma, indices, hw = plan["sigma"], plan["indices"], plan["latent_hw"]
    if (sigma.ndim != 3 or sigma.shape[1:] != (meta["accum"], dp_size) or sigma.shape[0] < steps
            or sigma.dtype != torch.float32 or indices.shape != sigma.shape or indices.dtype != torch.int32
            or hw.shape != (meta["samples"], 2) or hw.dtype != torch.int32):
        raise ValueError(f"Invalid or too short sigma schedule {tuple(sigma.shape)} for {steps} steps.")
    bounds = meta["scheduler"]
    if (not torch.isfinite(sigma).all() or sigma.min() < float(bounds.get("min_sigma", 0.001))
            or sigma.max() > float(bounds.get("max_sigma", 1.0)) or indices.min() < 0 or indices.max() >= meta["samples"]):
        raise ValueError(f"Invalid sigma value or sample index in {path}.")
    if _digest(plan) != plan["sha256"] or opt.get("sha256", plan["sha256"]) != plan["sha256"]:
        raise ValueError(f"Sigma schedule checksum mismatch: {path}")
    return plan


class SigmaSchedule:
    """Only this DP rank's FP32 column is placed on the training device."""

    def __init__(self, plan, rank, device):
        self.indices = plan["indices"][:, :, rank].flatten().tolist()
        self.hw = plan["latent_hw"].tolist()
        self.sigma = plan["sigma"][:, :, rank].contiguous().view(-1, 1).to(device)
        self.accum = plan["meta"]["accum"]

    def at(self, step, micro, sample):
        offset = step * self.accum + micro
        expected = self.indices[offset]
        actual = sample["meta"]["dataset_index"]
        hw = list(sample["inputs"]["latents"].shape[-2:])
        if expected != actual or self.hw[expected] != hw:
            raise ValueError(f"Sigma/sample mismatch at step {step + 1}, microstep {micro + 1}: "
                             f"expected index {expected}, shape {self.hw[expected]}, got {actual}, {hw}.")
        return self.sigma[offset]


def build_sigma_schedule(trainer, current_iter):
    opt = trainer.config.get("scheduler", {}).get("sigma_schedule")
    if opt is None:
        return None
    if not isinstance(opt, dict) or type(opt.get("enabled")) is not bool:
        raise ValueError("scheduler.sigma_schedule.enabled must be boolean.")
    if not opt["enabled"]:
        return None
    size, rank = get_data_parallel_world_size(), get_data_parallel_rank()
    plan = load_schedule(trainer.config, dp_size=size, steps=trainer.max_train_iters)
    sampler = trainer.dataloader_train.sampler
    meta = plan["meta"]
    if (not isinstance(sampler, DistributedSampler) or sampler.rank != rank or sampler.num_replicas != size
            or sampler.seed != meta["sampler_seed"] or sampler.shuffle != meta["shuffle"]
            or sampler.drop_last != meta["drop_last"] or len(sampler.dataset) != meta["samples"]):
        raise ValueError("Training sampler does not match the precomputed sigma schedule.")
    stamp = Path(trainer.output_train_dir) / "sigma_schedule.json"
    if current_iter and (not stamp.is_file() or json.loads(stamp.read_text())["sha256"] != plan["sha256"]):
        raise ValueError("Resume requires the original sigma schedule and sigma_schedule.json.")
    if is_main_process():
        record = dict(**meta, sha256=plan["sha256"], shape=list(plan["sigma"].shape))
        if not current_iter:
            stamp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        logger.info("[sigma] model={} shape={} seed={} resume={} sha256={}", meta["model"], record["shape"],
                    meta["seed"], current_iter, plan["sha256"])
    return SigmaSchedule(plan, rank, trainer.model.device)
