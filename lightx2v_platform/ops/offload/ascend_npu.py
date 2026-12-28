"""Ascend storage preparation and weight transfers."""

import torch

from lightx2v_platform.ops.offload.template import TorchBlockOffload


class NpuBlockOffload(TorchBlockOffload):
    validate_checkpoint = True
    allow_pageable_weights = True

    @staticmethod
    def copy_weight_(destination, source, *, non_blocking=False):
        """Copy matching views in storage order to avoid synchronous strided H2D transfers."""
        if destination.shape == source.shape and destination.dtype == source.dtype:
            if destination.is_contiguous() and source.is_contiguous():
                destination.view(-1).copy_(source.view(-1), non_blocking=non_blocking)
                return destination
            if destination.ndim == 2 and destination.t().is_contiguous() and source.t().is_contiguous():
                destination.t().view(-1).copy_(source.t().view(-1), non_blocking=non_blocking)
                return destination
        return destination.copy_(source, non_blocking=non_blocking)

    @staticmethod
    def prepare():
        # Byte views require ND storage, before any block buffers are created.
        torch.npu.config.allow_internal_format = False
