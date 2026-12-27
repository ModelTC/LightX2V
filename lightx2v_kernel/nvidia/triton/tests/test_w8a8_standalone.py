"""Exercise the in-tree Triton kernels without importing the CUDA extension."""

import lightx2v_kernel.nvidia.triton as lx
import pytest
import torch
from lightx2v_kernel.nvidia.triton import hardware
from lightx2v_kernel.nvidia.triton.w8a8 import dispatch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA GPU")


def test_sm80_fp8_refused(monkeypatch):
    monkeypatch.setattr(hardware, "get_device_info", lambda device: (80, 108))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "A100")
    with pytest.raises(RuntimeError, match="A100.*SM80"):
        lx.validate_fp8(0)


def _ops(fp8):
    if fp8:
        if torch.cuda.get_device_capability() < (8, 9):
            pytest.skip("no native FP8")
        return lx.fp8_quantize, lx.fp8_scaled_mm, lx.fp8_linear
    return lx.int8_quantize, lx.int8_scaled_mm, lx.int8_linear


@cuda
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (0, 11, 33),
        (7, 9, 17),
        (32, 64, 192),
        (129, 257, 768),
        (513, 193, 257),
        (1025, 4224, 1024),
        (1024, 1024, 4096),
        (1, 128, 32783),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_linear(shape, fp8, dtype):
    m, n, k = shape
    quant, mm, linear = _ops(fp8)
    torch.manual_seed(72)
    x = torch.randn((m, k), device="cuda", dtype=dtype)
    if m:
        x[0] = 0
    w = torch.randn((n, k), device="cuda", dtype=dtype)
    q, s = quant(x)
    b, t = quant(w)
    assert s.shape == (m, 1)
    assert s.dtype == torch.float32
    assert (s > 0).all()
    if m:
        assert q[0].float().count_nonzero() == 0
    vmax = 448 if fp8 else 127
    xmax = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12 if fp8 else 1e-10)
    torch.testing.assert_close(s, xmax / vmax, rtol=1e-6, atol=1e-18)
    ref = x.float() * (vmax / xmax)
    qref = ref.to(q.dtype).float() if fp8 else ref.round()
    assert (qref - q.float()).count_nonzero() <= q.numel() * 0.002
    # A float64 dot is exact for these bounded signed-integer inputs.
    dot = (q.double() @ b.double().t()).float() * s * t.t()
    for bias in (None, torch.randn((n,), device="cuda", dtype=dtype)):
        expected = dot if bias is None else dot + bias.float()
        y = mm(q, b.t(), s, t, dtype, bias)
        assert torch.isfinite(y).all()
        assert y.shape == (m, n)
        if m:
            err = (y.float() - expected).norm() / expected.norm().clamp_min(1e-12)
            assert err < (0.01 if fp8 else 0.003)
        torch.testing.assert_close(linear(x[None], b.t(), t, bias)[0], y, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("qmax", [7.0, 14.0, 448.0])
def test_strided_fp8(qmax):
    quant, mm, _ = _ops(True)
    x = torch.randn((157, 72), device="cuda", dtype=torch.float16)[:, ::2]
    a, s = quant(x, qmax=qmax, eps=1e-8)
    assert a.float().abs().max() <= qmax
    expected = a.float() @ a.float().t() * s * s.t()
    out = mm(a, a.t().contiguous(), s, s, torch.float32)
    torch.testing.assert_close(out, expected, atol=0.005, rtol=0.005)


@cuda
@pytest.mark.parametrize("fp8", [False, True])
def test_graph(fp8):
    q, _, linear = _ops(fp8)
    x = torch.randn((1300, 512), device="cuda", dtype=torch.bfloat16)
    b, t = q(torch.randn((4096, 512), device="cuda", dtype=x.dtype))
    args = (x, b.t(), t)
    expected = linear(*args)
    compiled = torch.compile(linear, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(*args), expected)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = linear(*args)
    x.zero_()
    g.replay()
    assert out.count_nonzero() == 0


@cuda
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("k", [128, 640, 2688])
def test_persistent_tiles_and_eager_rebinding(fp8, k):
    """Cross a ring wrap, partial tiles and nonuniform CTA work on Hopper."""
    if torch.cuda.get_device_capability() != (9, 0) or not dispatch._CAN_BIND:
        pytest.skip("Hopper direct launch path required")
    quant, mm, linear = _ops(fp8)
    m, n = 2491, 2263
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w, sw = quant(torch.randn((n, k), device=x.device, dtype=x.dtype))
    y = linear(x, w.T, sw)
    a, sa = quant(x)
    ref = (a.float() @ w.float().T) * sa * sw.T
    assert (y.float() - ref).norm() / ref.norm() < (0.01 if fp8 else 0.003)
    assert dispatch._linear_plans
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x2 = torch.randn_like(x)
        w2, s2 = quant(torch.randn((n, k), device=x.device, dtype=x.dtype))
        z = linear(x2, w2.T, s2)
        a2, sa2 = quant(x2)
        expected = mm(a2, w2.T, sa2, s2, x.dtype)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(z, expected, rtol=0, atol=0)
    assert not torch.equal(y, z)
    dispatch.install(x.device, {})
    assert not dispatch._linear_plans and not dispatch._quant_plans
    torch.testing.assert_close(z, linear(x2, w2.T, s2), rtol=0, atol=0)


@cuda
def test_quant_plan_specializations():
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("native FP8 required")
    base = torch.randn((193, 386), device="cuda", dtype=torch.bfloat16)
    for offset in (0, 1, 2):
        x = base[:, offset : offset + 384]
        for qmax in (7.0, 448.0, 14.0):
            q, s = lx.fp8_quantize(x, qmax=qmax)
            q2, s2 = lx.fp8_quantize(x.clone(), qmax=qmax)
            torch.testing.assert_close(s, s2, rtol=0, atol=0)
            assert torch.equal(q.view(torch.uint8), q2.view(torch.uint8))


@cuda
@pytest.mark.parametrize("fp8", [False, True])
def test_repeated_short_tma_without_warp_specialization(fp8):
    quant, mm, linear = _ops(fp8)
    for k in [560, 768]:
        x = torch.randn((528, k), device="cuda", dtype=torch.bfloat16)
        w, sw = quant(torch.randn((576, k), device=x.device, dtype=x.dtype))
        for _ in range(2):
            x.normal_()
            q, sa = quant(x)
            expected = mm(q, w.T, sa, sw, x.dtype)
            torch.testing.assert_close(linear(x, w.T, sw), expected, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("m", [17, 33, 111])
def test_hopper_short_fp8_rebinding(m):
    if torch.cuda.get_device_capability() != (9, 0) or not dispatch._CAN_BIND:
        pytest.skip("Hopper direct launch path required")
    n, k = 512, 384
    dispatch.install(torch.device("cuda", torch.cuda.current_device()), {})
    for step, stream in enumerate((torch.cuda.current_stream(), torch.cuda.Stream())):
        with torch.cuda.stream(stream):
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            w, sw = lx.fp8_quantize(torch.randn((n, k), device=x.device, dtype=x.dtype))
            a, sa = lx.fp8_quantize(x)
            out = lx.fp8_linear(x, w.T, sw)
            assert dispatch._linear_plans
            if step:
                # The same shape with shifted storage must not reuse an aligned specialization.
                unaligned = w.new_empty(w.numel() + 1)[1:].view_as(w)
                unaligned.copy_(w)
                fresh = lx.fp8_scaled_mm(a, unaligned.T, sa, sw, out.dtype)
                assert (fresh.float() - out.float()).norm() / out.float().norm() < 0.01
            ref = (a.float() @ w.float().T) * sa * sw.T
            assert (out.float() - ref).norm() / ref.norm() < 0.01


def test_hopper_short_fp8_dispatch(monkeypatch):
    monkeypatch.setattr(hardware, "get_device_info", lambda device: (90, 132))
    monkeypatch.setattr(dispatch, "_CAN_BIND", True)
    monkeypatch.setattr(dispatch, "_DESCRIPTORS", True)
    a = torch.empty((431, 6144), dtype=torch.float8_e4m3fn)
    b = torch.empty((8192, 6144), dtype=a.dtype).T
    assert dispatch.default_mm(a[:33], b)[1] == 32
    assert dispatch.default_mm(a[:127], b)[1] == 64
    assert dispatch.default_mm(a, b[:, :4096])[-1] == dispatch._MASKED
    assert dispatch.default_mm(a, b)[-1] == dispatch._TMA
    assert dispatch.default_mm(a, b[:, :4096], torch.empty(4096))[-1] == dispatch._TMA
    assert dispatch.default_mm(a.view(torch.int8), b[:, :4096].view(torch.int8))[-1] == dispatch._TMA
    monkeypatch.setattr(dispatch, "_CAN_BIND", False)
    assert dispatch.default_mm(a, b[:, :4096])[-1] == dispatch._TMA
