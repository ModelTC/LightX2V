# SPDX-License-Identifier: Apache-2.0
# SageAttention copyright 2024 Jintao Zhang, Haofeng Huang
# Adapted from SageAttention-gemini/sageattention/dist_lb.py.
# Modified for MAGI-2 Gluon only, request-scoped calibration and per-call buffers.
"""H100 wave scheduling and SP-group exchanges for long MAGI-2 attention."""

from __future__ import annotations

import math
import logging
from typing import NamedTuple

import torch
import torch.distributed as dist


class Transfer(NamedTuple):
    donor: int
    helper: int
    start: int
    end: int


def _waves(tokens: int) -> float:
    # 8 heads x 33 blocks = 2 waves on 132 SMs.
    pairs, rem = divmod((tokens + 191) // 192, 33)
    return 2 * pairs + rem / 16


def plan(rates: list[float], tokens: int) -> tuple[list[Transfer], list[int]]:
    """Map identical gathered ms/wave to identical, disjoint Q prefixes on every rank."""
    base = _waves(tokens)
    ranks = range(len(rates))
    delta = [0] * len(rates)
    if not all(math.isfinite(r) and r > 0 for r in rates) or (max(rates) - min(rates)) * base < 8:
        return [], delta

    # Assign a wave only if the projected slowest pair improves by >= 0.5 ms.
    # Model extra work on helpers, cap total shedding and never chain transfers.
    while True:
        costs = [(base + delta[i]) * rates[i] * (1.004 if delta[i] > 0 else 1) for i in ranks]
        d = max(ranks, key=costs.__getitem__)
        if delta[d] > 0 or delta[d] <= -24 or base + delta[d] <= 2:
            break
        candidates = [(rates[i] * (base + delta[i] + 1) * 1.004, i) for i in ranks if i != d and delta[i] >= 0]
        if not candidates:
            break
        after, h = min(candidates)
        if costs[d] - max(costs[d] - rates[d], after) < 0.5:
            break
        delta[d] -= 1
        delta[h] += 1

    # Give the largest donor a single best-fit helper when possible. Each
    # additional pair costs one full K/V transfer, regardless of Q slice size.
    transfers = []
    available = [max(v, 0) for v in delta]
    for d in sorted(ranks, key=delta.__getitem__):
        left = -delta[d]
        start = 0
        while left > 0:
            fits = [i for i in ranks if available[i] >= left]
            h = min(fits, key=available.__getitem__) if fits else max(ranks, key=available.__getitem__)
            count = min(left, available[h])
            end = start + (33 * (count // 2) + 16 * (count % 2)) * 192
            assert count > 0 and end < tokens
            transfers.append(Transfer(d, h, start, end))
            start = end
            left -= count
            available[h] -= count
    return transfers, delta


def _pack(state, start, end):
    meta = torch.cat([state["k_scale"], state["v_scale"], state["sinks_f32"], state["q_scale"][:, start:end].reshape(-1), state["lse_correction"][:, start:end].reshape(-1)])
    return state["k_int8"], state["v_fp8"].view(torch.uint8), state["q_int8"][:, start:end].contiguous(), meta


def _receive_buffers(state, size):
    q = state["q_int8"].new_empty((8, size, 128))
    meta = state["k_scale"].new_empty(state["num_k_blks"] + 128 + 8 + 16 * size)
    return torch.empty_like(state["k_int8"]), torch.empty_like(state["v_fp8"], dtype=torch.uint8), q, meta


def _unpack(state, payload):
    k, v, q, meta = payload
    size = q.size(1)
    ks, vs, sinks, qs, lc = meta.split([state["num_k_blks"], 128, 8, 8 * size, 8 * size])
    # Keep the donor's own K, V, scales, LSE correction and sink values.
    return dict(
        state, k_int8=k, v_fp8=v.view(torch.float8_e4m3fn), q_int8=q, k_scale=ks, v_scale=vs, sinks_f32=sinks, q_scale=qs.view(8, size), lse_correction=lc.view(8, size), qo_len=size, qo_pad_len=size
    )


class WaveBalance:
    """One SP group, shape and request. Never retain activation buffers across calls."""

    def __init__(self, group, device, tokens):
        self.group = group
        self.rank = dist.get_rank(group)
        self.device = device
        self.tokens = tokens
        self.waves = _waves(tokens)
        self.transfers = []
        self.comm = torch.cuda.Stream(device=device)
        self.start = torch.cuda.Event(enable_timing=True)
        self.stop = torch.cuda.Event(enable_timing=True)
        self.calls = 0

    def _calibrate(self):
        self.stop.synchronize()
        rate = self.start.elapsed_time(self.stop) / self.waves
        local = torch.tensor([rate], dtype=torch.float32, device=self.device)
        gathered = local.new_empty(8)
        dist.all_gather_into_tensor(gathered, local, group=self.group)
        rates = gathered.tolist()
        transfers, delta = plan(rates, self.tokens)
        self.waves = _waves(self.tokens) + delta[self.rank]
        self.transfers = [t for t in transfers if self.rank in (t.donor, t.helper)]
        if self.rank == 0:
            logging.getLogger(__name__).debug("Sage2 calibration %d: ms/wave=%s delta=%s transfers=%s", self.calls - 1, rates, delta, transfers)

    def _exchange(self, ops, compute):
        self.comm.wait_stream(compute)
        with torch.cuda.stream(self.comm):
            for work in dist.batch_isend_irecv(ops):
                work.wait()

    def run(self, state, out, launch):
        # Ignore the cold JIT launch, then calibrate three times. No per-layer
        # timing, host sync or additional collectives once the plan is fixed.
        if 2 <= self.calls <= 4:
            self._calibrate()
        measure = 1 <= self.calls <= 3
        self.calls += 1
        compute = torch.cuda.current_stream(self.device)
        forward, backward, received = [], [], []
        prefix = 0
        # Allocate on compute and retain references through both wait_streams.
        # All peers use the same global transfer order and the existing SP group.
        for donor, helper, start, end in self.transfers:
            sending = donor == self.rank
            peer = dist.get_global_rank(self.group, helper if sending else donor)
            if sending:
                payload = _pack(state, start, end)
                result = out[:, start:end]
                prefix = max(prefix, end)
            else:
                payload = _receive_buffers(state, end - start)
                result = out.new_empty((1, end - start, 8, 128))
                received.append((payload, result))
            forward.extend(dist.P2POp(dist.isend if sending else dist.irecv, t, peer, group=self.group) for t in payload)
            backward.append(dist.P2POp(dist.irecv if sending else dist.isend, result, peer, group=self.group))

        if forward:
            self._exchange(forward, compute)
        if measure:
            self.start.record(compute)
        launch(state, out[:, prefix:], prefix, self.tokens)
        if forward:
            compute.wait_stream(self.comm)
            for payload, result in received:
                launch(_unpack(state, payload), result, 0, result.size(1))
        if measure:
            self.stop.record(compute)
        if backward:
            # Post return receives only after local compute to avoid idle NCCL
            # kernels occupying SMs. Join before gating or reusing any buffers.
            self._exchange(backward, compute)
            compute.wait_stream(self.comm)
