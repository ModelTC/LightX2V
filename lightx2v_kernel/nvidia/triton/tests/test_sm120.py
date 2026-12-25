"""SM120 routing, numerical agreement, and CUDA Graph replay."""

import lightx2v_kernel_nvidia_triton as lx
import pytest
import torch
from lightx2v_kernel_nvidia_triton import hardware
from lightx2v_kernel_nvidia_triton.w8a8 import dispatch

sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


def test_dense_fp8_dispatch(monkeypatch):
    def select(sm, a, b):
        monkeypatch.setattr(hardware, "get_device_info", lambda device: (sm, 170))
        return dispatch.default_mm(a, b)[-1]

    a = torch.empty((257, 128), dtype=torch.float8_e4m3fn)
    b = torch.empty((256, 128), dtype=a.dtype).T
    assert select(120, a, b) == dispatch._SM120_FP8
    assert select(120, a, b[:, :-1]) == dispatch._MASKED
    assert select(120, a[:, :-16], b[:-16]) == dispatch._MASKED
    assert select(120, a, b.contiguous()) == dispatch._MASKED
    offset = torch.empty(a.numel() + 1, dtype=a.dtype)[1:].view_as(a)
    assert select(120, offset, b) == dispatch._MASKED
    assert select(120, a.view(torch.int8), b.view(torch.int8)) != dispatch._SM120_FP8
    for other in (89, 90, 100):
        assert select(other, a, b) != dispatch._SM120_FP8


@sm120
def test_fp8_configs_and_bias():
    x = torch.randn((259, 384), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((256, 384), device=x.device, dtype=x.dtype)
    a, sa = lx.fp8_quantize(x)
    b, sb = lx.fp8_quantize(w)
    ref = (a.double() @ b.double().T).float() * sa * sb.T
    bias = torch.randn((w.size(0),), device=x.device)
    out = torch.empty_like(ref)
    base = dispatch.default_mm(a, b.T, bias)
    assert base[-1] == dispatch._SM120_FP8
    for config in dispatch.mm_options(base):
        dispatch.launch_mm(a, b.T, sa, sb, bias, out, config)
        assert (out - ref - bias).norm() / ref.norm() < 0.001


@sm120
def test_fp8_pipeline_and_split_tail():
    if not dispatch._CAN_BIND:
        pytest.skip("requires compiled launcher binding")
    from lightx2v_kernel_nvidia_triton.w8a8.gemm.sm120 import _boundaries

    # Leave a partial wave and an odd number of K tiles. Select a grid
    # that exercises both the two-stream linear and the standalone reduction.
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    n, k = 4096, 6528
    mt = next(
        rows
        for rows in range(44, 180)
        if rows * (n // 128) >= 8 * sms and 0 < rows * (n // 128) % sms <= sms // 2 and _boundaries(rows * 128 - 11, n, sms)
    )
    m = mt * 128 - 11
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b, sb = lx.fp8_quantize(torch.randn((n, k), device=x.device, dtype=x.dtype))
    a, sa = lx.fp8_quantize(x)
    config = dispatch.default_mm(a, b.T)
    assert config[0] == 128 and config[-1] == dispatch._SM120_FP8
    ref = torch.empty((m, n), device=x.device, dtype=x.dtype)
    dispatch.launch_mm(a, b.T, sa, sb, None, ref, config)
    split = lx.fp8_scaled_mm(a, b.T, sa, sb, ref.dtype)
    assert (ref.float() - split.float()).norm() / ref.float().norm() < 0.001
    assert torch.equal(lx.fp8_linear(x, b.T, sb), ref)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x2, b2, sb2 = x.clone(), b.clone(), sb.clone()
        assert torch.equal(lx.fp8_linear(x2, b2.T, sb2), ref)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = lx.fp8_linear(x2[None], b2.T, sb2)
        for _ in range(2):
            x2.normal_()
            sb2.mul_(0.75)
            graph.replay()
            q, s = lx.fp8_quantize(x2)
            dispatch.launch_mm(q, b2.T, s, sb2, None, ref, config)
            assert torch.equal(y[0], ref)
    torch.cuda.current_stream().wait_stream(stream)
