"""Test GGML wire layouts, unaligned row starts, TP cropping and CUDA graph replay."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA GPU required")


@pytest.mark.parametrize("name", ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q6_K", "Q8_0"])
def test_packed_gguf(name):
    gguf = pytest.importorskip("gguf")
    from lightx2v_kernel_nvidia_triton.gguf import gguf_dequantize

    torch.manual_seed(42)
    qtype = gguf.GGMLQuantizationType[name]
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    rows, blocks = 17, 33
    raw = torch.randint(0, 256, (rows, blocks * size + 5), device="cuda", dtype=torch.uint8)[:, 2:-3]
    # Keep packed scales/minima finite while randomizing all payload bits.
    wire = raw.view(rows, blocks, size)
    floats = (torch.randn(rows, blocks, 2) * 0.125).half().cuda().view(torch.uint8)
    if name == "Q6_K":
        wire[:, :, -2:] = floats[:, :, :2]
    else:
        count = 4 if name.endswith("_1") else 2
        wire[:, :, :count] = floats[:, :, :count]
    ref = torch.from_numpy(gguf.quants.dequantize(raw.cpu().numpy().copy(), qtype)).cuda()
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for offset, width in [(0, blocks * block), (9, blocks * block - 11), (block - 1, blocks * block - block)]:
            out = gguf_dequantize(raw, int(qtype), width, offset, dtype)
            torch.testing.assert_close(out, ref[:, offset : offset + width].to(dtype), rtol=0, atol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = gguf_dequantize(raw, int(qtype), width, offset, dtype)
    graph.replay()
    torch.testing.assert_close(replay, out, rtol=0, atol=0)
