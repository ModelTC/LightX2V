# SPDX-License-Identifier: Apache-2.0
"""Bind the MAGI-2 slot manager once, without changing other models' offload backend."""

import torch

from lightx2v_platform.base.global_var import AI_DEVICE

from . import get_extension

EventSlotWeightAsyncStreamManager = get_extension("offload", "StagedEventSlotManager")
if EventSlotWeightAsyncStreamManager is None:
    from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager

__all__ = ["EventSlotWeightAsyncStreamManager", "get_load_stream"]


def get_load_stream(device, compute_stream):
    if get_extension("offload", "serial_load", False):
        return compute_stream
    return getattr(torch, AI_DEVICE).Stream(device=device)
