# SPDX-License-Identifier: Apache-2.0
"""SCCL all-to-all staging for Biren dual-die tensors."""

import torch
import torch.distributed as dist

from lightx2v_platform.registry_factory import PLATFORM_A2A_BACKEND_REGISTER


class _StagedWork:
    """Keep the send allocation alive until the asynchronous collective finishes."""

    def __init__(self, work, send):
        self._work = work
        self._send = send

    def wait(self, *args, **kwargs):
        result = self._work.wait(*args, **kwargs)
        self._send = None
        return result

    def __getattr__(self, name):
        return getattr(self._work, name)


@PLATFORM_A2A_BACKEND_REGISTER("torch")
class ScclUlyssesA2A:
    @staticmethod
    def exchange(input_tensor, group=None, async_op=False):
        send = input_tensor
        if input_tensor.ndim > 2:
            # SCCL needs a fresh 2D allocation. A view retains the original die layout.
            send = input_tensor.new_empty((input_tensor.shape[0], input_tensor.numel() // input_tensor.shape[0]))
            send.copy_(input_tensor.contiguous().view_as(send))
        output = torch.empty_like(send)
        work = dist.all_to_all_single(output, send, group=group, async_op=async_op)
        if work is not None:
            work = _StagedWork(work, send)
        return output.view(input_tensor.shape), work
