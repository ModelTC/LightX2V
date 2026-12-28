# SPDX-License-Identifier: Apache-2.0
"""Bind the MAGI-2 slot manager once, without changing other models' offload backend."""

from . import backend

if backend is None:
    from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager
else:
    EventSlotWeightAsyncStreamManager = backend.offload.StagedEventSlotManager

__all__ = ["EventSlotWeightAsyncStreamManager"]
