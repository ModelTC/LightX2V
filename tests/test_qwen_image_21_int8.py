import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA or ROCm")
class QwenImage21Int8CheckpointTest(unittest.TestCase):
    def setUp(self):
        from lightx2v.models.networks.qwen_image_21.model import QwenImage21TransformerModel
        from lightx2v.utils.registry_factory import MM_WEIGHT_REGISTER

        scheme = "int8-rocm" if torch.version.hip else "int8-triton"
        self.operator = MM_WEIGHT_REGISTER[scheme]("proj.weight", bias_name=None)
        self.model = object.__new__(QwenImage21TransformerModel)
        self.model.config = {"dit_quant_scheme": scheme}
        self.model.use_tp = False
        self.model.lazy_load = False
        self.model.device = torch.device("cuda")
        self.weight = torch.arange(96, dtype=torch.int8).reshape(8, 12)
        self.scale = torch.linspace(0.0031234, 0.0456789, 8).reshape(8, 1)

    def test_split_checkpoint_preserves_per_channel_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            save_file({"proj.weight": self.weight}, Path(directory) / "weights.safetensors")
            save_file({"proj.weight_scale": self.scale}, Path(directory) / "scales.safetensors")
            self.model.config["dit_quantized_ckpt"] = directory
            tensors = self.model._load_quant_ckpt(True, [])
            self.operator.load(tensors)
        if torch.version.hip:
            self.assertTrue(self.operator.weight.t().is_contiguous())
        torch.testing.assert_close(self.operator.weight.cpu(), self.weight, rtol=0, atol=0)
        torch.testing.assert_close(self.operator.weight_scale.cpu(), self.scale, rtol=0, atol=0)

    def test_invalid_channel_scale(self):
        tensors = {"proj.weight": self.weight.cuda()}
        with self.assertRaisesRegex(KeyError, "proj.weight_scale"):
            self.operator.load(tensors)
        tensors["proj.weight_scale"] = self.scale[:1].cuda()
        with self.assertRaisesRegex(ValueError, "proj.weight_scale"):
            self.operator.load(tensors)

    def test_real_projection_shapes(self):
        generator = torch.Generator().manual_seed(42)
        for k, n in ((4096, 4096), (4096, 12288), (12288, 4096)):
            with self.subTest(k=k, n=n):
                weight = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=generator)
                activation = torch.randint(-127, 128, (32, k), dtype=torch.int8, generator=generator)
                activation[:, 0] = 127
                scale = torch.linspace(0.0013, 0.0037, n).reshape(n, 1)
                self.operator.load({"proj.weight": weight.cuda(), "proj.weight_scale": scale.cuda()})
                row_scale = torch.tensor([0.25, 0.5, 1.0, 2.0]).repeat(8).reshape(-1, 1)
                result = self.operator.apply((activation * row_scale).cuda().bfloat16())
                reference = ((activation.int() @ weight.int().T).float() * row_scale * scale.T).bfloat16()
                torch.testing.assert_close(result.cpu(), reference, atol=0, rtol=0.008)

    @unittest.skipUnless(torch.version.hip, "ROCm block offload")
    def test_reuse_device_slot(self):
        op = type(self.operator)
        slot = op("blocks.0.proj.weight", "blocks.0.proj.bias", create_cuda_buffer=True)
        x = torch.full((32, 128), 127, dtype=torch.bfloat16, device="cuda")
        for index in range(2):
            prefix = f"blocks.{index}.proj"
            weight = torch.full((64, 128), index + 1, dtype=torch.int8)
            scale = torch.full((64, 1), 0.25 * (index + 1))
            bias = torch.full((64,), -64.0 * index, dtype=torch.bfloat16)
            source = {prefix + ".weight": weight, prefix + ".weight_scale": scale, prefix + ".bias": bias}
            if index == 0:
                slot.load(source)
                buffer_ptr = slot.weight_cuda_buffer.data_ptr()
            owner = op(prefix + ".weight", prefix + ".bias")
            owner.load(source)
            state = owner.state_dict()
            self.assertTrue(state[prefix + ".weight"].is_pinned())
            slot.load_state_dict(state, index)
            self.assertEqual(slot.weight.data_ptr(), buffer_ptr)
            self.assertTrue(slot.weight.t().is_contiguous())
            torch.testing.assert_close(slot.weight.cpu(), weight)
            torch.testing.assert_close(slot.weight_scale.cpu(), scale)
            ref = ((x.cpu().int() @ weight.int().T).float() * scale.T).bfloat16() + bias
            torch.testing.assert_close(slot.apply(x).cpu(), ref, atol=0, rtol=0)

    @unittest.skipUnless(torch.version.hip, "ROCm online quantization")
    def test_online_bf16(self):
        weight = self.weight.cuda().bfloat16()
        self.operator.load({"proj.weight": weight})
        self.assertTrue(self.operator.weight.t().is_contiguous())
        scale = weight.float().abs().amax(dim=1, keepdim=True) / 127
        torch.testing.assert_close(self.operator.weight_scale, scale)
        torch.testing.assert_close(self.operator.weight, (weight / scale).round().to(torch.int8))


class QwenImage21TensorParallelCheckpointTest(unittest.TestCase):
    def test_local_int8_shards_preserve_channel_scales(self):
        with patch.dict(os.environ, SKIP_PLATFORM_CHECK="1"):
            from lightx2v.models.networks.qwen_image_21.model import QwenImage21TransformerModel

        model = object.__new__(QwenImage21TransformerModel)
        model.use_tp = True
        model.device = torch.device("cpu")
        model.tp_size = 2
        weight = torch.arange(48, dtype=torch.int8).reshape(6, 8)
        scale = torch.linspace(0.0031234, 0.0456789, 6).reshape(6, 1)
        column = "transformer_blocks.0.attn.to_q"
        row = "transformer_blocks.0.attn.to_out.0"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "block.safetensors"
            save_file({column + ".weight": weight, column + ".weight_scale": scale, row + ".weight": weight.clone(), row + ".weight_scale": scale.clone()}, path)
            for scheme in ("int8-triton", "int8-rocm"):
                model.config = {"dit_quant_scheme": scheme, "tensor_parallel": True, "dit_quantized_ckpt": directory}
                for rank in range(2):
                    model.tp_rank = rank
                    with patch("torch.distributed.get_rank", return_value=rank):
                        tensors = model._load_quant_ckpt(unified_dtype=True, sensitive_layer=[])
                    expected = {
                        column + ".weight": weight.chunk(2, 0)[rank],
                        column + ".weight_scale": scale.chunk(2, 0)[rank],
                        row + ".weight": weight.chunk(2, 1)[rank],
                        row + ".weight_scale": scale,
                    }
                    for key, reference in expected.items():
                        with self.subTest(scheme=scheme, rank=rank, key=key):
                            torch.testing.assert_close(tensors[key], reference, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
