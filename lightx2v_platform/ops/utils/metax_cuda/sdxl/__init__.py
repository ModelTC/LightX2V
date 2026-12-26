"""Opt-in #1754 SDXL 1.0 for one serial, immutable-weight C500 runner."""

from copy import copy

import torch

from lightx2v.models.networks.sdxl.infer.unet import group_norm


class C500UNet:
    """Capture a single UNet step and refresh text projections between requests."""

    def __init__(self, original, weights):
        if "C500" not in torch.cuda.get_device_name() or "metax" not in torch.__version__:
            raise RuntimeError("Requires a MetaX C500 runner")
        try:
            from .kernels import geglu, residual_norm
        except OSError as error:
            raise RuntimeError("Build C500 SDXL kernels with bash lightx2v_platform/ops/utils/metax_cuda/sdxl/build.sh before enabling graph replay") from error

        self.gate = geglu
        self.add_norm = residual_norm
        self.weights = weights
        self.original = original
        self.attention = original.attention
        self.body = copy(self.original)
        self.body.spatial_transformer = self.spatial
        self.graph = None
        self.context = None
        self.keys_values = {}

    @staticmethod
    def project(w, name, context):
        return tuple(w.linear(name + ".to_" + kind)(context).view(2, 77, -1, 64) for kind in ("k", "v"))

    def cross(self, w, name, x, ctx, heads):
        if name not in self.keys_values:
            self.keys_values[name] = self.project(w, name, ctx)
        k, v = self.keys_values[name]
        q = w.linear(name + ".to_q")(x).view(2, x.size(1), heads, 64)
        y = self.body.attention.apply(q, k, v)
        return w.linear(name + ".to_out.0")(y.reshape_as(x))

    def spatial(self, w, p, x, context, heads, depth, cross_kv=None, block_ops=None):
        residual = x
        x = group_norm(w, p + ".norm", x, 1e-6)
        x = w.linear(p + ".proj_in")(x.flatten(2).transpose(1, 2))
        root = p + ".transformer_blocks."
        y = w.norm(root + "0.norm1").apply(x)
        for j in range(depth):
            q = root + str(j)
            delta = self.body.attend(w, q + ".attn1", y, y, heads)
            x, y = self.add_norm(x, delta, w.norm(q + ".norm2"))
            delta = self.cross(w, q + ".attn2", y, context, heads)
            x, y = self.add_norm(x, delta, w.norm(q + ".norm3"))
            hidden = w.linear(q + ".ff.net.0.proj")(y)
            delta = w.linear(q + ".ff.net.2")(self.gate(hidden))
            # Fuse the feed-forward residual into the next block, never past proj_out.
            if j + 1 < depth:
                x, y = self.add_norm(x, delta, w.norm(root + str(j + 1) + ".norm1"))
            else:
                x = x + delta
        x = w.linear(p + ".proj_out")(x)
        return x.transpose(1, 2).reshape_as(residual).contiguous() + residual

    def capture(self, w, args):
        self.keys_values.clear()
        self.buffers = {k: v.clone() for k, v in args.items()}
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            for _ in range(2):
                ref = self.body.infer(w, **self.buffers)
        torch.cuda.synchronize()
        if len(self.keys_values) != 70:
            raise RuntimeError("Unexpected SDXL 1.0 cross-attention layout")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.result = self.body.infer(w, **self.buffers)
        graph.replay()
        if not torch.equal(ref, self.result):
            raise RuntimeError("C500 graph replay differs from eager output")
        self.graph = graph

    def infer(self, w, **args):
        # External state must not be captured as a static graph input.
        if args.get("cross_kv") is not None or args.get("block_ops") is not None:
            return self.original.infer(w, **args)
        args.pop("cross_kv", None)
        args.pop("block_ops", None)
        ctx, sample = args["context"], args["sample"]
        if (
            not torch.is_inference_mode_enabled()
            or w is not self.weights
            or ctx.shape != (2, 77, 2048)
            or sample.shape != (2, 4, 128, 128)
            or ctx.dtype != torch.bfloat16
            or sample.dtype != torch.bfloat16
            or args["time_ids"].shape != (2, 6)
            or args["pooled"].shape != (2, 1280)
            or not all(t.is_cuda and t.device.index == torch.cuda.current_device() for t in args.values())
        ):
            return self.original.infer(w, **args)
        if self.graph is None:
            self.capture(w, args)
            self.context = ctx
        else:
            if any((v.size(), v.dtype, v.device) != (dst.size(), dst.dtype, dst.device) for k, dst in self.buffers.items() for v in (args[k],)):
                return self.original.infer(w, **args)
            # _text_conditioning creates a new tensor per request. Hold it strongly
            # and compare object identity, never allocator addresses or prompt strings.
            if ctx is not self.context:
                for p, pair in self.keys_values.items():
                    for dst, src in zip(pair, self.project(w, p, ctx)):
                        dst.copy_(src)
                self.context = ctx
            for k, dst in self.buffers.items():
                if k != "context":
                    dst.copy_(args[k])
            self.graph.replay()
        # Caller immediately consumes this BF16 output as a fresh FP32 Euler input.
        return self.result
