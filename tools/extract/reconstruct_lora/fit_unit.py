# Copyright 2026 The LightX2V Team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fit the trainable LoRA parameters of one frozen unit on paired calibration samples."""

import math
import random
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel


class LoRALinear(nn.Module):
    """Attach independent FP32 factors to an already frozen Linear."""

    def __init__(self, linear, down, up, alpha, trainable):
        super().__init__()
        self.base = linear
        self.scale = float(alpha) / down.shape[0]
        # Adam must own its FP32 parameters even when the initial factors are already on CPU.
        self.down = nn.Parameter(down.to(linear.weight.device, torch.float32, copy=True), requires_grad=trainable)
        self.up = nn.Parameter(up.to(linear.weight.device, torch.float32, copy=True), requires_grad=trainable)

    def forward(self, x):
        base = self.base(x)
        hidden = F.linear(x, self.down.to(x.dtype))
        return base + F.linear(hidden, self.up.to(x.dtype)) * self.scale


def mse(prediction, target, mask=None):
    difference = (prediction.float() - target.float()).square()
    if mask is not None:
        difference = difference[mask]
    return difference.mean()


def mix_input(record, student_prob, generator):
    student, teacher = record["x"], record["teacher_input_x"]
    if student_prob == 0:
        return {**record, "x": teacher}
    mask = torch.rand(student.shape, device=student.device, generator=generator) < student_prob
    return {**record, "x": torch.where(mask, student, teacher)}


def fit_unit(unit, samples, *, steps, learning_rate, gradient_clip, accumulation, seed, student_prob=1.0):
    """Sample one record per microstep. The unit defines loss(prediction, record).

    Records are already on the unit's device. Training may draw padded records
    and mix paired inputs. Both evaluations use only original student inputs.
    """
    parameters = [p for p in unit.parameters() if p.requires_grad]
    if not parameters:
        return None
    device = parameters[0].device
    distributed = dist.is_initialized()
    wrapped = DistributedDataParallel(unit, device_ids=[device.index] if device.type == "cuda" else None, broadcast_buffers=False) if distributed else unit
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    sampler = random.Random(seed)
    mixer = torch.Generator(device=device).manual_seed(seed) if student_prob < 1 else None

    @torch.no_grad()
    def evaluate():
        total, count = 0.0, 0
        for record in samples:
            if not record.get("padding"):
                total += float(unit.loss(unit(record), record))
                count += 1
        stats = torch.tensor([total, count], device=device, dtype=torch.float64)
        if distributed:
            dist.all_reduce(stats)
        return (stats[0] / stats[1]).item()

    initial = evaluate()
    if not math.isfinite(initial):
        raise FloatingPointError("Non-finite initial reconstruction loss")
    original = [p.detach().to("cpu", copy=True) for p in parameters]
    for _ in steps:
        optimizer.zero_grad(set_to_none=True)
        for micro_step in range(accumulation):
            record = sampler.choice(samples)
            if mixer is not None:
                record = mix_input(record, student_prob, mixer)
            sync = micro_step == accumulation - 1
            with wrapped.no_sync() if distributed and not sync else nullcontext():
                loss = unit.loss(wrapped(record), record)
                (loss / accumulation).backward()
        # The last microstep has already synchronized gradients across DDP ranks.
        torch.nn.utils.clip_grad_norm_(parameters, gradient_clip, error_if_nonfinite=True)
        optimizer.step()

    final = evaluate()
    accepted = math.isfinite(final) and final <= initial
    if not accepted:
        # Restore the same Parameter objects registered with DDP.
        with torch.no_grad():
            for parameter, saved in zip(parameters, original, strict=True):
                parameter.copy_(saved)
    return {"initial_mse": initial, "optimized_mse": final, "retained_mse": final if accepted else initial, "accepted": accepted}
