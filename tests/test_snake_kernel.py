"""Unit tests for the fused Triton Snake and SnakeBeta activation kernels."""

from __future__ import annotations

import pytest
import torch

import lightx2v.models.audio_encoders.hf.snake_kernel as snake_mod
from lightx2v.models.audio_encoders.hf.cosmos3.sound_tokenizer import Cosmos3AudioDecoder
from lightx2v.models.audio_encoders.hf.magi2.audio_vae import OobleckDecoder
from lightx2v.models.audio_encoders.hf.seedvc.bigvgan.activations import Snake, SnakeBeta
from lightx2v.models.audio_encoders.hf.snake_kernel import HAS_TRITON, can_use_triton_snake, snake, snake_eager

requires_cuda_triton = pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="CUDA + Triton required")


def _assert_bit_exact(out: torch.Tensor, ref: torch.Tensor) -> None:
    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    assert torch.equal(out.isnan(), ref.isnan())
    valid = ~ref.isnan()
    int_t = torch.int16 if out.element_size() == 2 else torch.int32
    assert torch.equal(out.view(int_t)[valid], ref.view(int_t)[valid])


@requires_cuda_triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("logscale", [False, True])
@pytest.mark.parametrize("use_beta", [False, True])
def test_snake_exhaustive_16bit_bitwise_exact(dtype: torch.dtype, logscale: bool, use_beta: bool) -> None:
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(dtype).cuda()
    finite = bits[torch.isfinite(bits)]
    x = finite.view(1, 1, -1).expand(1, 8, -1).contiguous()
    if logscale:
        alpha = torch.tensor([-2.5, -1.0, -0.25, 0.0, 0.25, 0.7, 1.5, 3.0], device="cuda", dtype=dtype)
        beta = torch.tensor([-3.0, -0.5, 0.0, 0.1, 0.5, 1.2, 2.0, -1.5], device="cuda", dtype=dtype)
    else:
        alpha = torch.tensor([0.0, 1e-4, 0.1, 0.5, 1.0, 2.3, 5.0, 12.5], device="cuda", dtype=dtype)
        beta = torch.tensor([0.0, 1e-3, 0.2, 0.8, 1.0, 3.1, 7.0, 15.0], device="cuda", dtype=dtype)
    beta_arg = beta if use_beta else None
    assert can_use_triton_snake(x, alpha, beta_arg)
    ref = snake_eager(x, alpha, beta_arg, logscale=logscale)
    out = snake(x, alpha, beta_arg, logscale=logscale)
    _assert_bit_exact(out, ref)


@requires_cuda_triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 16, 1), (2, 32, 4099), (2, 8, 4, 17), (1, 16, 0)])
@pytest.mark.parametrize("logscale", [False, True])
def test_snake_shapes_and_non_contiguous(dtype: torch.dtype, shape: tuple[int, ...], logscale: bool) -> None:
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    alpha = torch.randn(1, shape[1], 1, device="cuda", dtype=dtype)
    beta = torch.randn(shape[1], device="cuda", dtype=dtype)
    if not logscale:
        alpha = alpha.abs() + 0.05
        beta = beta.abs() + 0.05
    ref = snake_eager(x, alpha, beta, logscale=logscale)
    out = snake(x, alpha, beta, logscale=logscale)
    _assert_bit_exact(out, ref)

    if len(shape) == 3 and shape[2] > 1:
        x_nc = x.transpose(1, 2).contiguous().transpose(1, 2)
        assert not x_nc.is_contiguous()
        ref_nc = snake_eager(x_nc, alpha, beta, logscale=logscale)
        out_nc = snake(x_nc, alpha, beta, logscale=logscale)
        _assert_bit_exact(out_nc, ref_nc)


def test_snake_cpu_and_autograd_fallback() -> None:
    x = torch.randn(2, 8, 32, requires_grad=True)
    alpha = (torch.rand(1, 8, 1) + 0.1).requires_grad_(True)
    beta = (torch.rand(8) + 0.1).requires_grad_(True)
    assert not can_use_triton_snake(x, alpha, beta)
    out = snake(x, alpha, beta, logscale=True)
    ref = snake_eager(x, alpha, beta, logscale=True)
    assert torch.equal(out, ref)
    out.sum().backward()
    assert x.grad is not None and alpha.grad is not None and beta.grad is not None


@requires_cuda_triton
def test_snake_cuda_autograd_falls_back_cleanly() -> None:
    x = torch.randn(2, 8, 64, device="cuda", requires_grad=True)
    alpha = torch.randn(8, device="cuda", requires_grad=True)
    beta = torch.randn(8, device="cuda", requires_grad=True)
    assert not can_use_triton_snake(x, alpha, beta)
    out = snake(x, alpha, beta, logscale=True)
    out.sum().backward()
    assert x.grad is not None and alpha.grad is not None and beta.grad is not None


@requires_cuda_triton
def test_snake_non_current_cuda_device() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires at least 2 CUDA devices")
    torch.cuda.set_device(0)
    x = torch.randn(2, 16, 128, device="cuda:1", dtype=torch.bfloat16)
    alpha = torch.randn(16, device="cuda:1", dtype=torch.bfloat16)
    beta = torch.randn(16, device="cuda:1", dtype=torch.bfloat16)
    out = snake(x, alpha, beta, logscale=True)
    ref = snake_eager(x, alpha, beta, logscale=True)
    assert out.device == x.device
    assert torch.equal(out, ref)


@requires_cuda_triton
def test_snake_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(7)
    x_static = torch.randn(1, 64, 4096, device="cuda", dtype=torch.bfloat16)
    alpha = torch.randn(64, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn(64, device="cuda", dtype=torch.bfloat16)
    # Warmup JIT outside capture
    _ = snake(x_static, alpha, beta, logscale=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_static = snake(x_static, alpha, beta, logscale=True)

    x_new = torch.randn_like(x_static)
    x_static.copy_(x_new)
    graph.replay()
    ref = snake_eager(x_new, alpha, beta, logscale=True)
    assert torch.equal(y_static, ref)


@requires_cuda_triton
def test_snake_opcheck_and_compile_fullgraph() -> None:
    x = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16)
    alpha = torch.randn(16, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn(16, device="cuda", dtype=torch.bfloat16)
    torch.library.opcheck(snake_mod._snake_cuda_op, (x, alpha, beta, True, 1e-9))
    torch.library.opcheck(snake_mod._snake_cuda_op, (x, alpha, None, False, 1e-9))

    compiled = torch.compile(lambda t, a, b: snake(t, a, b, logscale=True), backend="aot_eager", dynamic=True, fullgraph=True)
    out = compiled(x, alpha, beta)
    ref = snake_eager(x, alpha, beta, logscale=True)
    assert torch.equal(out, ref)


@requires_cuda_triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_audio_decoders_e2e_bitwise_exact(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    torch.manual_seed(123)
    models_and_inputs = [
        (
            Cosmos3AudioDecoder(channels=32, input_channels=16, audio_channels=2, upsampling_ratios=[4, 2], channel_multiples=[2, 4]),
            torch.randn(1, 16, 32, device="cuda", dtype=dtype),
        ),
        (
            OobleckDecoder(channels=32, input_channels=16, audio_channels=2, upsampling_ratios=[4, 2], channel_multiples=[2, 4]),
            torch.randn(1, 16, 32, device="cuda", dtype=dtype),
        ),
        (
            Snake(32, alpha_logscale=True),
            torch.randn(2, 32, 512, device="cuda", dtype=dtype),
        ),
        (
            SnakeBeta(32, alpha_logscale=False),
            torch.randn(2, 32, 512, device="cuda", dtype=dtype),
        ),
    ]
    for model, inp in models_and_inputs:
        model = model.to(device="cuda", dtype=dtype).eval()
        with torch.inference_mode():
            out_fused = model(inp)
            with monkeypatch.context() as mp:
                mp.setattr(snake_mod, "can_use_triton_snake", lambda *args, **kwargs: False)
                out_eager = model(inp)
        assert torch.equal(out_fused, out_eager), f"E2E mismatch in {type(model).__name__} ({dtype})"


@requires_cuda_triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_minimax_h3_audio_vae_e2e_bitwise_exact(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    try:
        from lightx2v.models.audio_encoders.hf.minimax_h3.audio_vae import (
            MiniMaxH3AudioBigVGANDecoder,
            MiniMaxH3AudioEncoder,
            MiniMaxH3AudioSnakeBeta,
        )
    except ModuleNotFoundError as exc:
        pytest.skip(f"Optional dependency missing for MiniMax-H3 audio VAE import: {exc}")

    torch.manual_seed(456)
    models_and_inputs: list[tuple[torch.nn.Module, torch.Tensor]] = [
        (
            MiniMaxH3AudioEncoder(d_model=32, strides=(2, 4), d_latent=16),
            torch.randn(1, 1, 256, device="cuda", dtype=dtype),
        ),
        (
            MiniMaxH3AudioSnakeBeta(32),
            torch.randn(2, 32, 512, device="cuda", dtype=dtype),
        ),
    ]
    if dtype == torch.float32:
        models_and_inputs.append(
            (
                MiniMaxH3AudioBigVGANDecoder(
                    in_channels=16,
                    upsample_initial_channel=64,
                    upsample_rates=(4, 2),
                    upsample_kernel_sizes=(8, 4),
                    resblock_kernel_sizes=(3, 7),
                    resblock_dilation_sizes=((1, 3, 5), (1, 3, 5)),
                ),
                torch.randn(1, 16, 32, device="cuda", dtype=dtype),
            )
        )
    for model, inp in models_and_inputs:
        model = model.to(device="cuda", dtype=dtype).eval()
        with torch.inference_mode():
            out_fused = model(inp)
            with monkeypatch.context() as mp:
                mp.setattr(snake_mod, "can_use_triton_snake", lambda *args, **kwargs: False)
                out_eager = model(inp)
        assert torch.equal(out_fused, out_eager), f"E2E mismatch in {type(model).__name__} ({dtype})"
