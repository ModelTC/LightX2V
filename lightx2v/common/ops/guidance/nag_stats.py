from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from loguru import logger

if TYPE_CHECKING:
    from torch import Tensor
    from torch.distributed import ProcessGroup

    from .nag_state import NAGConfig, NAGRequest

METRICS = {
    "guided_ratio": "mean ||P + (scale-1)(P-N)||_1 / ||P||_1 before clipping",
    "clipped_fraction": "fraction of tokens whose guided ratio exceeds tau",
    "difference_ratio": "mean ||P-N||_1 / ||P||_1",
    "deviation_ratio": "mean ||NAG(P,N) - P||_1 / ||P||_1, the relative change written back to the text attention",
}


class NAGStats:
    """Accumulate per-token NAG statistics on device and write them once per request.

    Every active step starts with begin_step. Each text cross-attention call then
    appends one block record in execution order. Records stay on device until
    save, so recording adds no host synchronization.
    """

    def __init__(self, request: NAGRequest, group: ProcessGroup | None = None):
        self.request = request
        self.path = Path(request.stats_path)
        self.group = group
        self.steps: list[int] = []
        self.records: list[list[Tensor]] = []

    def begin_step(self, step_index: int):
        self.steps.append(step_index)
        self.records.append([])

    def record(self, positive: Tensor, negative: Tensor, config: NAGConfig, tp_group: ProcessGroup | None = None):
        if not self.records:
            raise RuntimeError("NAGStats.begin_step must run before the first record")
        positive = positive.float()
        difference = positive - negative.float()
        guided = positive + (config.scale - 1) * difference
        norms = torch.stack([torch.linalg.vector_norm(value, ord=1, dim=-1, keepdim=True) for value in (positive, guided, difference)])
        if tp_group is not None:
            dist.all_reduce(norms, op=dist.ReduceOp.SUM, group=tp_group)
        positive_norm, guided_norm, difference_norm = norms.unbind(0)

        # 与 apply_normalized_attention_guidance 使用相同的截断系数。
        clip = (positive_norm * config.tau / guided_norm.masked_fill(guided_norm == 0, 1)).clamp_max(1)
        deviation_norm = torch.linalg.vector_norm(guided.mul_(clip).sub_(positive).mul_(config.alpha), ord=1, dim=-1, keepdim=True)
        if tp_group is not None:
            dist.all_reduce(deviation_norm, op=dist.ReduceOp.SUM, group=tp_group)

        # 列依次为有效 token 数和四项指标在有效 token 上的和，用掩码求和避免布尔索引的同步。
        valid = positive_norm > 0
        denominator = positive_norm.masked_fill(~valid, 1)
        guided_ratio = guided_norm / denominator
        weight = valid.float()
        values = (weight, guided_ratio, (guided_ratio > config.tau).float(), difference_norm / denominator, deviation_norm / denominator)
        self.records[-1].append(torch.stack([(value * weight).sum() for value in values]))

    def save(self):
        if not self.records:
            raise RuntimeError("NAG statistics are empty: no denoising step ran with NAG active")
        block_counts = {len(step) for step in self.records}
        if len(block_counts) != 1 or 0 in block_counts:
            raise RuntimeError(f"NAG statistics need the same nonzero block count on every step, got {sorted(block_counts)}")
        device = self.records[0][0].device
        # 记录可能来自 offload 的计算流，汇总前等待设备上的全部工作完成。
        getattr(torch, device.type).synchronize(device)
        table = torch.stack([torch.stack(step) for step in self.records])
        if self.group is not None:
            dist.all_reduce(table, op=dist.ReduceOp.SUM, group=self.group)
        if dist.is_initialized() and dist.get_rank() != 0:
            return

        table = table.double().cpu()
        tokens = table[..., 0]
        if (tokens == 0).any():
            raise RuntimeError("A NAG statistics record covers no query tokens")
        metrics = {
            "guided_ratio": table[..., 1] / tokens,
            "clipped_fraction": table[..., 2] / tokens,
            "difference_ratio": table[..., 3] / tokens,
            "deviation_ratio": table[..., 4] / tokens,
        }
        steps = []
        for row, step in enumerate(self.steps):
            step_tokens = tokens[row].sum()
            steps.append(
                {
                    "step": step,
                    "mean": {name: float((value[row] * tokens[row]).sum() / step_tokens) for name, value in metrics.items()},
                    "blocks": [{name: float(value[row, block]) for name, value in metrics.items()} for block in range(table.shape[1])],
                }
            )
        config = self.request.config
        report = {
            "nag_negative_prompt": self.request.prompt,
            "nag_scale": config.scale,
            "nag_tau": config.tau,
            "nag_alpha": config.alpha,
            "nag_sigma_end": config.sigma_end,
            "metrics": METRICS,
            "steps": steps,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"Saved NAG statistics for {len(steps)} steps to {self.path}")
