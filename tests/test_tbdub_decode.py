import unittest
from types import SimpleNamespace

import torch


class TBDubDecodeTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "The runner requires a CUDA platform")
    def test_chunked_decode_preserves_motion_context_and_tail(self):
        from lightx2v.models.runners.wan.wan_tbdub_runner import TBDubRunner

        calls = []

        def decode(z, first, last):
            calls.append((z.size(1), first, last))
            pixels = z.repeat_interleave(4, dim=1)
            return pixels[:, 3 if first else 0 :].unsqueeze(0)

        latents = torch.linspace(-1, 1, 26).reshape(1, 26, 1, 1)
        runner = SimpleNamespace(vae_decoder=SimpleNamespace(cached_decode_withflag=decode), vram_lock="gpu.lock", motion_frames=5, _pixels=TBDubRunner._pixels)
        frames = TBDubRunner._decode_frames(runner, latents, 94)
        self.assertEqual(calls, [(12, True, False), (12, False, False), (2, False, True)])
        full = latents.repeat_interleave(4, dim=1)[:, 3:]
        torch.testing.assert_close(frames, TBDubRunner._pixels(full[:, 5:99]))
