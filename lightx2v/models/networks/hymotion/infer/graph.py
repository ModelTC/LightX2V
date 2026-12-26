"""Opt-in fixed-shape replay for a single HY-Motion inference stream."""

from copy import copy

import torch
from loguru import logger

from lightx2v_platform.ops.rope.hymotion import HYMotionRoPE

from .encoders import final_layer, timestep_frequencies


class HYMotionGraph:
    """Keep the original inference path for requests outside the captured signature."""

    def __init__(self, original, weights, platform):
        devices = {"cambricon_mlu": "mlu", "metax_cuda": "cuda", "ascend_npu": "npu"}
        if platform not in devices:
            raise ValueError(f"hymotion_graph is unavailable on {platform}")
        if original.use_compile or weights.apply_rope_to_single_branch or len(weights.double_blocks) != 9 or len(weights.single_blocks) != 18:
            raise ValueError("Expected uncompiled HY-Motion-1.0 with joint RoPE")
        rotary = weights.double_blocks[0].rotary_emb
        for block in (*weights.double_blocks, *weights.single_blocks):
            if block.rotary_emb is not rotary or block.num_heads != 20 or block.head_dim != 64:
                raise ValueError("HY-Motion graph requires 27 blocks sharing one 20x64 rotary embedding")
        self.device = rotary.cos.device
        if self.device.type != devices[platform] or rotary.rope.layout != "interleaved" or rotary.rope.compute_dtype != torch.float32:
            raise ValueError("Expected interleaved FP32 RoPE on the selected accelerator")
        self.platform = platform
        self.runtime = getattr(torch, self.device.type)
        self.weights = weights
        self.original = original
        self.fast = copy(original)
        self.fast.apply_rope = HYMotionRoPE(platform, rotary)
        self.fast.time_freqs = tuple(timestep_frequencies(enc.embedding_dim).to(self.device) for enc in (weights.timestep_encoder, weights.text_refiner.timestep_encoder))
        self.graph = None

    def _capture(self, fn, args):
        runtime = self.runtime
        self.inputs = tuple(t.contiguous().clone() for t in args)
        self.owner = runtime.current_stream()
        self.stream = runtime.Stream()
        self.stream.wait_stream(self.owner)
        with runtime.stream(self.stream):
            for _ in range(4):
                reference = fn(*self.inputs)
        self.owner.wait_stream(self.stream)
        runtime.synchronize()
        graph_type = {"cambricon_mlu": "MLUGraph", "metax_cuda": "CUDAGraph", "ascend_npu": "NPUGraph"}[self.platform]
        graph = getattr(runtime, graph_type)()
        with runtime.graph(graph, stream=self.stream):
            self.output = fn(*self.inputs)
        graph.replay()
        if not torch.equal(self.output, reference):
            raise RuntimeError("HY-Motion graph replay differs from eager execution")
        self.graph = graph
        logger.info(f"Captured HY-Motion {graph_type} on {self.device}")

    def _forward(self, *args):
        # MLU captures all conditioning. Other platforms refresh it outside the graph.
        if self.platform == "cambricon_mlu":
            return self.fast.infer(self.weights, *args)
        motion, text, adapter, mask = args
        features = self.fast.run_blocks(self.weights, motion, text, adapter, mask)
        if self.platform == "metax_cuda":
            return features
        return final_layer(self.weights.final_layer, features[:, : motion.shape[1]], adapter)

    def infer(self, weights, x, ctxt_input, vtxt_input, timesteps, attn_mask, ctxt_mask_temporal):
        args = (x, ctxt_input, vtxt_input, timesteps, attn_mask, ctxt_mask_temporal)
        if (
            weights is not self.weights
            or not torch.is_inference_mode_enabled()
            or x.shape != (2, 360, 201)
            or ctxt_input.shape != (2, 128, 4096)
            or vtxt_input.shape != (2, 1, 768)
            or timesteps.shape != (2,)
            or attn_mask.shape != (2, 1, 488, 488)
            or ctxt_mask_temporal.shape != (2, 128)
            or x.dtype != torch.bfloat16
            or any(t.device != self.device for t in args)
            or self.runtime.current_device() != self.device.index
            or (self.graph is not None and self.runtime.current_stream() != self.owner)
        ):
            return self.original.infer(weights, *args)

        if self.platform != "cambricon_mlu":
            prepared = self.fast.prepare(weights, x, ctxt_input, vtxt_input, timesteps, ctxt_mask_temporal)
            args = (*prepared, attn_mask)
        if self.graph is None:
            self._capture(self._forward, args)
        else:
            for dst, src in zip(self.inputs, args):
                if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
                    raise ValueError("HY-Motion replay input signature changed")
                dst.copy_(src)
            self.graph.replay()

        if self.platform == "metax_cuda":
            # MACA captures the 27 transformer blocks only.
            return final_layer(weights.final_layer, self.output[:, : x.shape[1]], args[2])
        # The next replay overwrites the graph's static output.
        return self.output.clone()
