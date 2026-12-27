"""Static SDXL UNet step for a serial MetaX C500 runner."""

import os
import zlib

import torch

from .. import SDXLOps, UNetState


class MetaXOps(SDXLOps):
    @staticmethod
    def available():
        return (
            os.getenv("LIGHTX2V_SDXL_METAX_OPTIMIZE") == "1"
            and "metax" in torch.__version__
            and "C500" in torch.cuda.get_device_name()
            and torch.cuda.get_device_properties(torch.cuda.current_device()).warp_size == 64
        )

    def save_image(self, picture, path):
        if path.suffix.lower() == ".png":
            picture.save(path, compress_level=1, compress_type=zlib.Z_RLE)
            return
        super().save_image(picture, path)

    def bind(self, infer_cls, config, weights):
        try:
            from .kernels import geglu, residual_norm
        except OSError as error:
            raise RuntimeError("Build the C500 kernels with bash lightx2v_platform/ops/sdxl/metax_cuda/build.sh") from error
        fast = infer_cls(config, activation=geglu, add_norm=residual_norm)
        return C500UNet(fast, weights, super().bind(infer_cls, config, weights))


class C500UNet:
    """Keep graph buffers stable and refresh text projections on each new request."""

    def __init__(self, infer, weights, fallback):
        self.unet = infer
        self.weights = weights
        self.fallback = fallback
        self.graph = None
        self.state = UNetState(cache=True)

    def capture(self, inputs):
        self.stream = torch.cuda.current_stream()
        self.buffers = {name: tensor.clone() for name, tensor in inputs.items()}
        side = torch.cuda.Stream()
        side.wait_stream(self.stream)
        with torch.cuda.stream(side):
            for _ in range(2):
                self.unet.infer(self.weights, **self.buffers, state=self.state, step=0)
        self.stream.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            self.result = self.unet.infer(self.weights, **self.buffers, state=self.state, step=0)
        self.graph = graph

    def __call__(self, *, state, step, **inputs):
        sample, context = inputs["sample"], inputs["context"]
        if (
            not torch.is_inference_mode_enabled()
            or sample.shape != (2, 4, 128, 128)
            or context.shape != (2, 77, 2048)
            or sample.dtype != torch.bfloat16
            or context.dtype != torch.bfloat16
            or inputs["pooled"].shape != (2, 1280)
            or inputs["time_ids"].shape != (2, 6)
            or not all(t.is_cuda and t.device.index == torch.cuda.current_device() for t in inputs.values())
        ):
            return self.fallback(**inputs, state=state, step=step)
        if self.graph is None:
            self.state.kv.clear()
            self.capture(inputs)
        else:
            if self.stream != torch.cuda.current_stream() or any(t.shape != self.buffers[name].shape or t.dtype != self.buffers[name].dtype for name, t in inputs.items()):
                return self.fallback(**inputs, state=state, step=step)
            if self.request is not state:
                for name, pair in self.state.kv.items():
                    heads = pair[0].size(2)
                    for dst, src in zip(pair, self.unet.project_kv(self.weights, name, context, heads)):
                        dst.copy_(src)
            for name, dst in self.buffers.items():
                if name != "context":
                    dst.copy_(inputs[name])
        self.request = state
        self.graph.replay()
        # The caller converts this BF16 buffer to FP32 before the next step.
        return self.result
