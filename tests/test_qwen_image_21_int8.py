import tempfile
import unittest
from pathlib import Path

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
                result = self.operator.apply(activation.cuda().bfloat16())
                reference = ((activation.int() @ weight.int().T).float() * scale.T).bfloat16()
                torch.testing.assert_close(result.cpu(), reference, atol=0, rtol=0.008)

    @unittest.skipUnless(torch.version.hip, "ROCm online quantization")
    def test_online_bf16(self):
        weight = self.weight.cuda().bfloat16()
        self.operator.load({"proj.weight": weight})
        self.assertTrue(self.operator.weight.t().is_contiguous())
        scale = weight.float().abs().amax(dim=1, keepdim=True) / 127
        torch.testing.assert_close(self.operator.weight_scale, scale)
        torch.testing.assert_close(self.operator.weight, (weight / scale).round().to(torch.int8))


if __name__ == "__main__":
    unittest.main()
