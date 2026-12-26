"""Static graphs are local to a serial SF3D runner, never shared across runners."""

import os
from pathlib import Path

import torch

from .pack import quantize


class _Graph:
    def __init__(self, fn, args):
        self.args = tuple(a.clone(memory_format=torch.preserve_format) for a in args)
        self.signature = self._signature(args)
        side = torch.mlu.Stream()
        side.wait_stream(torch.mlu.current_stream())
        with torch.mlu.stream(side):
            for _ in range(3):
                fn(*self.args)
        torch.mlu.current_stream().wait_stream(side)
        torch.mlu.synchronize()
        self.g = torch.mlu.MLUGraph()
        with torch.mlu.graph(self.g, stream=side):
            self.out = fn(*self.args)

    @staticmethod
    def _signature(args):
        return tuple((a.shape, a.dtype, a.device, a.stride()) for a in args)

    def __call__(self, fn, *args):
        if self.signature != self._signature(args):
            return fn(*args)
        for dst, a in zip(self.args, args):
            dst.copy_(a)
        self.g.replay()
        return self.out


class SF3DAcceleration:
    def __init__(self, weights, inner):
        self.scene = self.clip = self.background = os.getenv("SF3D_MLU_GRAPH", "1") == "1" and hasattr(torch.mlu, "MLUGraph")
        self.pack = quantize if os.getenv("SF3D_MLU_PACK", "1") == "1" and Path(__file__).with_name("texture.so").is_file() else None
        self.graphs = {}
        self.overlap = os.getenv("SF3D_MLU_OVERLAP", "1") == "1"
        self.corners = os.getenv("SF3D_MLU_CORNERS", "1") == "1"
        geometry = (Path(__file__).parent / "host/sf_geometry.so").is_file()
        self.raster = geometry and os.getenv("SF3D_MLU_RASTER", "1") == "1"
        weights.mlu_fast = weights.image_estimator.mlu_fast = inner.mlu_fast = self

    def _run(self, key, fn, *args):
        if key not in self.graphs:
            self.graphs[key] = _Graph(fn, args)
        return self.graphs[key](fn, *args)

    def scene_codes(self, fn, w, batch, infer):
        keys = tuple(batch)
        return self._run(keys, lambda *xs: fn(w, dict(zip(keys, xs)), infer), *batch.values())

    def mask(self, net, x):
        return self._run("mask", net, x)

    def clip_image(self, fn, w, x):
        return self._run("clip", lambda inp: fn(w, inp), x)
