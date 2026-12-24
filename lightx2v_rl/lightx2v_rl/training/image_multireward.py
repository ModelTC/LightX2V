"""The public DiffusionART four-reward objective and its scalar reporting."""

import asyncio
from dataclasses import dataclass

import aiohttp
import torch
import torch.distributed as dist

from lightx2v_rl.algorithms.fewstep.advantages import compute_weighted_advantages
from lightx2v_rl.rewards.client import compute_score_async
from lightx2v_rl.rewards.common import DIFFUSIONART_REWARD_SCALES, GENEVAL_DIAGNOSTICS
from lightx2v_rl.rewards.endpoint_pool import normalize_endpoints, select_endpoint

NAMES = tuple(DIFFUSIONART_REWARD_SCALES)
TAGS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")


@dataclass
class MultiRewardScores:
    raw: torch.Tensor  # [prompt group, sample, component]
    diagnostics: torch.Tensor
    names: tuple = NAMES

    def scaled(self):
        return self.raw / self.raw.new_tensor([DIFFUSIONART_REWARD_SCALES[name] for name in self.names])

    def training_signal(self, prompts, *, max_group_std=False):
        scaled = self.scaled()
        local_size = self.raw.shape[0] * self.raw.shape[1]
        prompts = [prompt for prompt in prompts for _ in range(self.raw.shape[1])]
        rank = 0
        if dist.is_initialized():
            world_size, rank = dist.get_world_size(), dist.get_rank()
            group_parts = [None] * world_size
            dist.all_gather_object(group_parts, prompts)
            prompts = [prompt for part in group_parts for prompt in part]
            score_parts = [torch.empty_like(scaled) for _ in range(world_size)]
            dist.all_gather(score_parts, scaled.contiguous())
            scaled = torch.cat(score_parts)
        centered = compute_weighted_advantages(
            dict(zip(self.names, scaled.reshape(-1, len(self.names)).T, strict=True)),
            prompts,
            dict.fromkeys(self.names, 1 / len(self.names)),
            max_group_std=max_group_std,
            epsilon=1e-4,
        )
        offset = rank * local_size
        return centered[offset : offset + local_size].reshape(self.raw.shape[:2])

    def report(self, phase, *, tags=None):
        scaled = self.scaled()
        metrics = {f"{phase}/reward": scaled.sum(dim=-1)}
        for index, name in enumerate(self.names):
            metrics[f"{phase}/reward/raw/{name}"] = self.raw[..., index]
            metrics[f"{phase}/reward/fixed_normalized/{name}"] = scaled[..., index]
        prefix = f"{phase}/diagnostics/geneval"
        for index, name in enumerate(GENEVAL_DIAGNOSTICS[: self.diagnostics.shape[-1]]):
            value = self.diagnostics[..., index]
            metric = name.removeprefix("geneval_")
            metrics[f"{prefix}/{metric}"] = value
            if tags is not None:
                for tag in TAGS:
                    mask = torch.tensor([item == tag for item in tags], device=value.device, dtype=torch.bool)
                    metrics[f"{prefix}/tag/{tag}/{metric}"] = value[mask]
        sums = torch.stack([value.double().sum() for value in metrics.values()])
        counts = sums.new_tensor([value.numel() for value in metrics.values()])
        totals = torch.stack((sums, counts))
        if dist.is_initialized():
            dist.all_reduce(totals)
        means = {key: (total / count).item() for key, total, count in zip(metrics, *totals, strict=True) if count.item()}
        if tags is not None:
            for metric in ("accuracy", "strict_accuracy"):
                values = [means[f"{prefix}/tag/{tag}/{metric}"] for tag in TAGS if f"{prefix}/tag/{tag}/{metric}" in means]
                if values:
                    means[f"{prefix}/{metric}_macro"] = sum(values) / len(values)
                    means[f"{prefix}/{metric}_tags_present"] = len(values)
        return means


def score_multireward_groups(
    groups,
    config,
    device,
    *,
    source,
    evaluation=False,
    geneval_only=False,
):
    groups = list(groups)
    components = NAMES
    if config.get("pickscore_only", False):
        components = ("pickscore",)
    elif geneval_only:
        components = ("geneval",)
    has_geneval = "geneval" in components
    diagnostics = (GENEVAL_DIAGNOSTICS if evaluation else GENEVAL_DIAGNOSTICS[:1]) if has_geneval else ()
    names = (*components, *diagnostics)
    endpoints = normalize_endpoints(config["multireward_endpoint"], name="multireward_endpoint")
    colocated = config.get("placement", "http") == "colocate" and dist.is_initialized()

    async def score():
        limit = config.get("max_concurrent_samples", 4)
        semaphore = asyncio.Semaphore(limit)
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=limit)) as session:

            async def sample(row, image):
                async with semaphore:
                    scores = await compute_score_async(
                        source,
                        image.unsqueeze(0),
                        row["prompt"],
                        {"metadata": row["extra_info"]["metadata"] if has_geneval else None, "evaluation": evaluation},
                        session=session,
                        endpoint=select_endpoint(endpoints, name="multireward_endpoint"),
                        weights={**dict.fromkeys(components, 1.0), **dict.fromkeys(diagnostics, 0.0)},
                        aggregation="sum",
                        timeout_seconds=config["timeout_seconds"],
                    )
                    return [scores[name + "_raw"] for name in names]

            return await asyncio.gather(*(sample(row, image) for row, images in groups for image in images))

    if colocated:
        dist.barrier()
    values = asyncio.run(score())
    if colocated:
        dist.barrier()
    samples = len(groups[0][1]) if groups else 1
    tensor = torch.tensor(values, dtype=torch.float32, device=device).reshape(len(groups), samples, len(names))
    return MultiRewardScores(tensor[..., : len(components)], tensor[..., len(components) :], components)
