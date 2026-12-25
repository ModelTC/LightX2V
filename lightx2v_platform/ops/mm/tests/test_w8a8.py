"""Exercise the shared MMWeight, HF and projection-group contracts on NVIDIA GPUs."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA GPU required")


@pytest.mark.parametrize("kind", ["int8", "fp8"])
def test_weight_hf_and_shared_quant(kind):
    from lightx2v.common.ops.mm.mm_weight import MM_WEIGHT_REGISTER
    from lightx2v.common.ops.mm.optimized_linear import make_projection_group
    from lightx2v.models.input_encoders.hf.q_linear import QuantLinearFp8, QuantLinearInt8
    from lightx2v.utils.quantized_checkpoint import keep_fp32_weight_scale

    scheme = f"{kind}-triton"
    assert keep_fp32_weight_scale("x.weight_scale", scheme)

    if kind == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        with pytest.raises(RuntimeError, match="FP8"):
            MM_WEIGHT_REGISTER[scheme]("x.weight", None)
        with pytest.raises(RuntimeError, match="FP8"):
            QuantLinearFp8(128, 128)
        return

    torch.manual_seed(42)
    x = torch.randn(2, 7, 256, device="cuda", dtype=torch.bfloat16)
    x[0, 0].zero_()
    layers, outputs = [], []
    hf = QuantLinearFp8 if kind == "fp8" else QuantLinearInt8
    for n in (128, 192):
        layer = MM_WEIGHT_REGISTER[scheme]("x.weight", "x.bias")
        w, sw = layer.act_quant_func(torch.randn(n, x.shape[-1], dtype=x.dtype, device=x.device))
        bias = torch.randn(n, device=x.device, dtype=x.dtype)
        layer.load({"x.weight": w, "x.weight_scale": sw, "x.bias": bias})
        assert layer.weight.stride() == (1, x.shape[-1])
        assert layer.weight_scale.dtype == torch.float32
        mod = hf(x.shape[-1], n, dtype=x.dtype).to(x.device)
        mod.load_state_dict({"weight": w, "weight_scale": sw, "bias": bias})
        flat = x.flatten(0, 1)
        out = layer.apply(flat)
        q, sx = layer.act_quant_func(flat)
        ref = ((q.float() @ w.float().t()) * sx * sw.t() + bias.float()).to(out.dtype)
        torch.testing.assert_close(out, ref, rtol=0.01, atol=0.01)
        torch.testing.assert_close(mod(x).flatten(0, 1), out.to(x.dtype), rtol=0.01, atol=0.01)
        compiled = torch.compile(mod, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), mod(x))
        layers.append(layer)
        outputs.append(out)
    for packed in (False, True):
        group = make_projection_group(layers, packed=packed)
        assert group is not None
        for result, expected in zip(group.apply(flat), outputs, strict=True):
            torch.testing.assert_close(result, expected, rtol=0.01, atol=0.01)
    # A reloaded weight must invalidate the packed view.
    layers[0].weight = torch.zeros_like(layers[0].weight)
    torch.testing.assert_close(group.apply(flat)[0], layers[0].apply(flat))


def test_triton_rmsnorm_registration():
    from lightx2v.common.ops.norm.rms_norm_weight import RMS_WEIGHT_REGISTER, RMSWeightTriton

    norm = RMS_WEIGHT_REGISTER["rmsnorm-triton"](None)
    assert isinstance(norm, RMSWeightTriton)
    x = torch.randn(16, 256, device="cuda", dtype=norm.infer_dtype)
    expected = torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), eps=norm.eps)
    torch.testing.assert_close(norm.apply(x), expected.to(x.dtype), rtol=0.01, atol=0.01)


def test_group128_scales():
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Native FP8 required")
    from lightx2v_platform.ops.mm.w8a8 import fp8_group128_quantize

    x = torch.randn(19, 384, device="cuda", dtype=torch.bfloat16)
    x[0, :128] = 0
    q, scale = fp8_group128_quantize(x)
    ref = x.float().reshape(19, 3, 128).abs().amax(-1).clamp_min(1e-10) / 448
    torch.testing.assert_close(scale, ref, rtol=1e-6, atol=0)
    assert q.shape == x.shape and torch.isfinite(q.float()).all()
    with pytest.raises(ValueError, match="128"):
        fp8_group128_quantize(x[:, :-1])


@pytest.mark.parametrize("kind", ["int8", "fp8"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_quantize_on_load(kind, device):
    from lightx2v.common.ops.mm.mm_weight import MM_WEIGHT_REGISTER

    if kind == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Native FP8 required")
    layer = MM_WEIGHT_REGISTER[f"{kind}-triton"]("x.weight", "x.bias")
    layer.set_config({"weight_auto_quant": True})
    w = torch.randn(96, 256, device=device, dtype=torch.bfloat16)
    b = torch.randn(96, device=device, dtype=torch.bfloat16)
    w[0].zero_()
    layer.load({"x.weight": w, "x.bias": b})
    if device == "cpu":
        layer.to_cuda()
    assert layer.weight.shape == (256, 96)
    assert layer.weight.dtype == (torch.int8 if kind == "int8" else torch.float8_e4m3fn)
    assert layer.weight_scale.dtype == torch.float32
    assert layer.bias.shape == (96,)
    x = torch.randn(8, 256, device="cuda", dtype=layer.infer_dtype)
    out = layer.apply(x)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[:, 0], layer.bias[0].expand(8))


@pytest.mark.parametrize("kind", ["int8", "fp8"])
def test_cuda_graph(kind):
    from lightx2v.common.ops.mm.mm_weight import MM_WEIGHT_REGISTER

    if kind == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("Native FP8 required")
    layer = MM_WEIGHT_REGISTER[f"{kind}-triton"]("x.weight", None)
    x = torch.randn(32, 128, device="cuda", dtype=layer.infer_dtype)
    w, sw = layer.act_quant_func(torch.randn(192, 128, dtype=x.dtype, device=x.device))
    layer.load({"x.weight": w, "x.weight_scale": sw})
    expected = layer.apply(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer.apply(x)
    graph.replay()
    torch.testing.assert_close(out, expected)
    x.zero_()
    graph.replay()
    torch.testing.assert_close(out, torch.zeros_like(out))
