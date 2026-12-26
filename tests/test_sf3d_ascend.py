"""Compare Ascend texture paths on the same device, without model weights."""

import os
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.getenv("PLATFORM") == "ascend_npu", "requires Ascend and the SF3D environment")
class TestSF3DAscend(unittest.TestCase):
    def test_dilation(self):
        import torch

        from lightx2v.models.networks.sf3d.infer import geometry
        from lightx2v_platform.ops.sf3d_ascend import dilate_fill

        generator = torch.Generator().manual_seed(42)
        for size, steps in ((16, 0), (31, 1), (256, 2), (1024, 6)):
            rgb = torch.rand((1, 3, size, size), generator=generator)
            mask = torch.rand((1, 1, size, size), generator=generator) > 0.65
            mask[:, :, :12, :12] = False
            mask[:, :, 0, 0] = True
            cases = [mask]
            if size == 31:
                cases.extend([torch.zeros_like(mask), torch.ones_like(mask)])
            for valid in cases:
                image = (rgb * valid).to("npu")
                valid = valid.to("npu")
                with self.subTest(size=size, steps=steps), patch.object(geometry, "UV_PADDING", None):
                    expected = geometry.dilate_fill(image, valid, steps)
                    actual = dilate_fill(image, valid, steps)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_corner_order(self):
        import torch
        from uv_unwrapper import Unwrapper

        from lightx2v_platform.ops.sf3d import _PerCornerUnwrapper

        uv = torch.tensor([[0.5, 1.0], [0.0, 0.0], [0.75, 0.25], [0.5, 1.0], [0.75, 0.25], [0.25, 0.5]])
        expected, faces = Unwrapper()._get_unique_face_uv(uv)
        actual, corners = _PerCornerUnwrapper()._get_unique_face_uv(uv)
        self.assertTrue(torch.equal(actual[corners], expected[faces]))


if __name__ == "__main__":
    unittest.main()
