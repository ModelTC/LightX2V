"""Quaternion standardization and graph capture for HY-Motion."""

from dataclasses import dataclass

import torch

from lightx2v_platform.base.global_var import PLATFORM


def standardize_quaternion(quaternions: torch.Tensor) -> torch.Tensor:
    if quaternions.device.type == "mlu":
        # MLU where can flip individual components when broadcasting a single sign per quaternion.
        negative = (quaternions[..., :1] < 0).expand_as(quaternions).contiguous()
        return torch.where(negative, -quaternions, quaternions)

    from hymotion.utils.geometry import standardize_quaternion as _standardize_quaternion

    return _standardize_quaternion(quaternions)


def smooth_quaternions(quats, reference):
    if quats.device.type == "mlu":
        from .hymotion_mlu.smoothing import smooth_quaternions as mlu_smooth

        return mlu_smooth(quats, reference)
    return reference(quats)


@dataclass(frozen=True)
class GraphBackend:
    graph_type: str
    rope: str
    capture_conditioning: bool = False
    capture_projection: bool = True


BACKENDS = {
    "cambricon_mlu": GraphBackend("MLUGraph", "hymotion_mlu_rope", capture_conditioning=True),
    "metax_cuda": GraphBackend("CUDAGraph", "hymotion_metax_rope", capture_projection=False),
    "ascend_npu": GraphBackend("NPUGraph", "hymotion_npu_rope"),
}


class GraphReplay:
    def __init__(self, device):
        if PLATFORM not in BACKENDS:
            raise ValueError(f"hymotion_graph is unavailable on {PLATFORM}")
        self.backend = BACKENDS[PLATFORM]
        self.device = device
        self.runtime = getattr(torch, device.type)
        self.graph = None

    def accepts(self, args, shapes):
        if not torch.is_inference_mode_enabled() or self.runtime.current_device() != self.device.index:
            return False
        if any(t.device != self.device or t.shape != shape for t, shape in zip(args, shapes, strict=True)):
            return False
        if self.graph is not None:
            return self.runtime.current_stream() == self.owner and self.dtypes == tuple(t.dtype for t in args)
        self.dtypes = tuple(t.dtype for t in args)
        return True

    def _capture(self, forward, args):
        runtime = self.runtime
        self.inputs = tuple(t.clone(memory_format=torch.contiguous_format) for t in args)
        self.owner = runtime.current_stream()
        self.stream = runtime.Stream()
        self.stream.wait_stream(self.owner)
        with runtime.stream(self.stream):
            for _ in range(4):
                forward(*self.inputs)
        self.owner.wait_stream(self.stream)
        runtime.synchronize()
        graph = getattr(runtime, self.backend.graph_type)()
        with runtime.graph(graph, stream=self.stream):
            self.output = forward(*self.inputs)
        self.graph = graph

    def run(self, forward, args):
        if self.graph is None:
            self._capture(forward, args)
        else:
            for dst, src in zip(self.inputs, args, strict=True):
                dst.copy_(src)
        self.graph.replay()
        return self.output


def graph_blocks(weights, freqs, motion_length, text_length):
    if PLATFORM == "ascend_npu":
        from .ascend_npu.hymotion import build_blocks

        return build_blocks(weights, freqs, motion_length, text_length)
    return None
