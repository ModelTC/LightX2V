"""Run rembg's U2Net on MLU while keeping its image and mask processing."""

from pathlib import Path

import onnx
import torch
from onnx2torch import convert
from onnx2torch.node_converters.resize import OnnxResize
from torch import nn


def _specialize_resizes(net):
    # rembg always supplies a 320x320 input. Resolve the feature sizes once on
    # CPU so Resize never needs to read a shape tensor back from the MLU.
    sizes = {}

    def remember_size(module, inputs, output):
        sizes[module] = tuple(output.shape[-2:])

    handles = [module.register_forward_hook(remember_size) for module in net.modules() if isinstance(module, OnnxResize)]
    try:
        net(torch.zeros(1, 3, 320, 320, device="cpu", dtype=torch.float32))
    finally:
        for handle in handles:
            handle.remove()

    for node in net.graph.nodes:
        if node.op != "call_module":
            continue
        layer = net.get_submodule(node.target)
        if layer in sizes:
            if layer.onnx_mode != "linear":
                raise ValueError("Expected bilinear interpolation in U2Net")
            node.args = (node.args[0],)
            node.kwargs = {}
            net.set_submodule(node.target, nn.Upsample(size=sizes[layer], mode="bilinear", align_corners=layer.align_corners))

    net.graph.eliminate_dead_code()
    net.graph.lint()
    net.recompile()
    net.delete_all_unused_submodules()


class MLUBackground:
    """Session interface used by rembg's U2netSession for mask prediction."""

    def __init__(self, session, device):
        self.inputs = session.inner_session.get_inputs()
        self.device = device
        path = Path(session.u2net_home()) / "u2net.onnx"
        # Conversion initializes temporary CPU parameters before loading weights.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            net = convert(onnx.load(str(path))).eval()
            _specialize_resizes(net)
        self.net = net.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)

    def get_inputs(self):
        return self.inputs

    @torch.inference_mode()
    def run(self, output_names, feed):
        image = torch.from_numpy(feed[self.inputs[0].name])
        if image.shape != (1, 3, 320, 320):
            raise ValueError("U2Net expects a 320x320 RGB image after rembg preprocessing")
        image = image.to(self.device, memory_format=torch.channels_last)
        previous = torch.backends.cnnl.allow_tf32
        try:
            torch.backends.cnnl.allow_tf32 = False
            fast = getattr(self, "mlu_fast", None)
            outputs = fast.mask(self.net, image) if fast is not None and fast.background else self.net(image)
        finally:
            torch.backends.cnnl.allow_tf32 = previous
        return [output.cpu().numpy() for output in outputs]
