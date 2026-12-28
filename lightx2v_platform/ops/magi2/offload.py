# SPDX-License-Identifier: Apache-2.0
"""Bind the MAGI-2 slot manager once, without changing other models' offload backend."""

from . import get_extension

EventSlotWeightAsyncStreamManager = get_extension("offload", "StagedEventSlotManager")
if EventSlotWeightAsyncStreamManager is None:
    from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager

__all__ = ["EventSlotWeightAsyncStreamManager"]
