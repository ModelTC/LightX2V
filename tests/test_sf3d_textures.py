"""Compare native texture paths with the original implementation, without weights."""

import os
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("PLATFORM") in ("cambricon_mlu", "metax_cuda"), "requires an MLU590 or MetaX C500")
class TestSF3DTextures(unittest.TestCase):
    def test_texture_bytes_and_dither(self):
        import numpy as np
        import torch

        from lightx2v.models.networks.sf3d.infer.system import _bake_texture, float32_to_uint8_np

        if os.environ["PLATFORM"] == "cambricon_mlu":
            from lightx2v_platform.ops.sf3d_fast import pack

            if "MLU590" not in torch.mlu.get_device_name(0) or not Path(pack.__file__).with_name("texture.so").is_file():
                self.skipTest("requires the MLU590 BANG C extension")

            device = torch.device("mlu")
            paths = [lambda: {"pack": pack.quantize}, lambda: {"pack": pack.prepare_noise(device)}]
        else:
            from lightx2v_platform.ops.sf3d_metax import available, bake

            device = torch.device("cuda")
            if not available(device, {"bake_resolution": 1024, "foreground_ratio": 0.85, "deterministic_algorithms": True}):
                self.skipTest("requires the C500 MACA extension")
            paths = [lambda: {"metax_bake": bake}]

        self.addCleanup(np.random.set_state, np.random.get_state())
        rng = torch.Generator().manual_seed(42)
        valid = torch.rand((1024, 1024), generator=rng) > 0.7
        valid[:16, :16] = False
        valid[0, 0] = True
        values = torch.rand((int(valid.sum()), 3), generator=rng)
        values[::3] = torch.tensor([0.5, 0.5, 1.0])
        values, valid = values.to(device), valid.to(device)
        np.random.seed(42)
        image = _bake_texture(values, valid)
        color = float32_to_uint8_np(image)
        normal = float32_to_uint8_np(image, np.all(image == (0.5, 0.5, 1.0), axis=-1, keepdims=True))
        after = np.random.rand(8)
        for init in paths:
            np.random.seed(42)
            options = init()
            np.testing.assert_array_equal(_bake_texture(values, valid, **options), color)
            np.testing.assert_array_equal(_bake_texture(values, valid, normal=True, **options), normal)
            np.testing.assert_array_equal(np.random.rand(8), after)


if __name__ == "__main__":
    unittest.main()
