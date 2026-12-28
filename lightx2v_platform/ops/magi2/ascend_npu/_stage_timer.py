# SPDX-License-Identifier: Apache-2.0
"""Opt-in per-forward NPU event timings. Disabled stages keep the original function."""

from __future__ import annotations

import os
from functools import wraps
from itertools import count

import torch
from loguru import logger

ENABLED = os.getenv("MAGI2_STAGE_TIMER") == "1" and (os.getenv("MAGI2_STAGE_TIMER_ALL") == "1" or os.getenv("RANK", "0") == "0")
_events: list[tuple[str, object, object]] = []
_forwards = count()


def stage_timer(name):
    def decorate(fn):
        if not ENABLED:
            return fn

        @wraps(fn)
        def timed(*args, **kwargs):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            result = fn(*args, **kwargs)
            end.record()
            _events.append((name, start, end))
            return result

        return timed

    return decorate


def flush_stage_timers():
    if not _events:
        return
    forward = next(_forwards)
    totals = {}
    try:
        torch.npu.synchronize()
        for name, start, end in _events:
            totals[name] = totals.get(name, 0.0) + start.elapsed_time(end)
    finally:
        _events.clear()
    logger.info("[StageTimer] Rank {} - forward={} {}", os.getenv("RANK", "0"), forward, " ".join(f"{name}={ms:.3f}ms" for name, ms in sorted(totals.items())))
    try:
        from mindiesd.layers.mhmoe.stage_timer import flush_moe_stages

        flush_moe_stages(forward)
    except ImportError:
        return
    except Exception as exc:
        logger.warning("MindIE stage timing unavailable: {}", exc)
