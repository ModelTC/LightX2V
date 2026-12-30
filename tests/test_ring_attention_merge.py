import pytest
import torch

from lightx2v.common.ops.attn import ring_attn


def reference(out, lse, block_out, block_lse):
    new_lse = torch.logaddexp(lse, block_lse)
    merged_out = torch.exp(lse - new_lse).unsqueeze(-1) * out + torch.exp(block_lse - new_lse).unsqueeze(-1) * block_out
    return merged_out, new_lse


def test_cpu_falls_back_to_pytorch():
    out = torch.randn(7, 3, 16)
    lse = torch.randn(7, 3)
    block_out = torch.randn_like(out)
    block_lse = torch.randn_like(lse)
    expected = reference(out, lse, block_out, block_lse)
    actual = ring_attn._merge_attention_blocks(out, lse, block_out, block_lse)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])


def test_triton_launch_failure_falls_back(monkeypatch):
    out = torch.randn(7, 3, 16)
    lse = torch.randn(7, 3)
    block_out = torch.randn_like(out)
    block_lse = torch.randn_like(lse)
    expected = reference(out, lse, block_out, block_lse)
    monkeypatch.setattr(ring_attn, "_merge_attention_blocks_triton", lambda *args: None)
    actual = ring_attn._merge_attention_blocks(out, lse, block_out, block_lse)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("shape", [(37, 7, 64), (31, 5, 128), (17, 3, 192)])
def test_triton_matches_pytorch(shape):
    sequence, heads, head_dim = shape
    generator = torch.Generator(device="cuda").manual_seed(sum(shape))
    first_out = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    first_lse = torch.randn(sequence, heads, device="cuda", generator=generator)
    block_out = torch.randn_like(first_out)
    block_lse = torch.randn_like(first_lse)

    out, lse = ring_attn._merge_attention_blocks(None, None, first_out, first_lse)
    expected = reference(first_out.float(), first_lse, block_out, block_lse)
    actual = ring_attn._merge_attention_blocks(out, lse, block_out, block_lse)
    torch.cuda.synchronize()

    assert actual[0].dtype == torch.float32
    torch.testing.assert_close(actual[0], expected[0], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual[1], expected[1], atol=2e-6, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_triton_handles_extreme_lse():
    lse = torch.tensor([-1000.0, -100.0, 0.0, 100.0, 1000.0], device="cuda").view(5, 1)
    out = torch.randn(5, 1, 32, device="cuda")
    block_out = torch.randn(5, 1, 32, device="cuda", dtype=torch.bfloat16)
    expected = reference(out, lse, block_out, -lse)
    actual = ring_attn._merge_attention_blocks(out.clone(), lse.clone(), block_out, -lse)
    torch.cuda.synchronize()

    assert torch.isfinite(actual[0]).all()
    assert torch.isfinite(actual[1]).all()
    torch.testing.assert_close(actual[0], expected[0], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual[1], expected[1], atol=2e-6, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_unsupported_head_dim_falls_back():
    out = torch.randn(3, 2, 257, device="cuda")
    lse = torch.randn(3, 2, device="cuda")
    block_out = torch.randn_like(out, dtype=torch.bfloat16)
    block_lse = torch.randn_like(lse)
    expected = reference(out, lse, block_out, block_lse)
    actual = ring_attn._merge_attention_blocks(out.clone(), lse.clone(), block_out, block_lse)
    torch.cuda.synchronize()

    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
