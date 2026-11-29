import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lightx2v_train.runtime.ops.fusion.mlu.models.qwen_image import configure
from lightx2v_train.runtime.ops.fusion.mlu.rotary import mlu_complex_rope, supports_mlu_complex_rope


def test_missing_vendor_rotary_keeps_native_norm(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_mlu_ops", None)
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock

    block = QwenImageTransformerBlock(dim=128, num_attention_heads=2, attention_head_dim=64)
    processor = block.attn.processor
    configure(SimpleNamespace(transformer_blocks=[block]), {"complex_rope", "adaptive_layer_norm"})
    assert block.attn.processor is processor
    assert "forward" in vars(block)


@pytest.fixture
def mlu():
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("requires a Cambricon MLU")
    torch.manual_seed(42)
    return torch.device("mlu")


@pytest.mark.parametrize("heads", [24, 30])
def test_complex_rope_matches_eager_with_strided_gradients(mlu, heads):
    pytest.importorskip("torch_mlu_ops")
    angles = torch.randn(65, 64)
    freq = torch.polar(torch.ones_like(angles), angles).to(mlu)
    shape = (1, len(freq), heads, 128)
    inputs = tuple(torch.randn(shape, device=mlu, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    incoming = tuple(torch.randn((1, heads, len(freq), 128), device=mlu, dtype=torch.bfloat16).transpose(1, 2) for _ in inputs)
    assert supports_mlu_complex_rope(*inputs, freq)
    assert not supports_mlu_complex_rope(*inputs, freq.detach().requires_grad_())
    reference = tuple(torch.view_as_real(torch.view_as_complex(x.float().unflatten(-1, (-1, 2))) * freq[:, None]).flatten(-2).to(x.dtype) for x in inputs)
    result = mlu_complex_rope(*inputs, freq)
    torch.testing.assert_close(result, reference, rtol=0.008, atol=1e-5)
    grads = torch.autograd.grad(result, inputs, incoming)
    expected_grads = torch.autograd.grad(reference, inputs, incoming)
    torch.testing.assert_close(grads, expected_grads, rtol=0.008, atol=1e-5)


def test_modulated_layer_norm_preserves_bf16_scale_rounding(mlu):
    from lightx2v_train.runtime.ops.fusion.mlu.normalization import modulated_layer_norm

    states = torch.randn(1, 17, 3072, device=mlu, dtype=torch.bfloat16, requires_grad=True)
    scale, shift = torch.randn(2, 1, states.size(-1), device=mlu, dtype=torch.bfloat16).unbind()
    with torch.autocast("mlu", torch.bfloat16):
        ref = F.layer_norm(states, (states.size(-1),), eps=1e-6) * (1 + scale[:, None]) + shift[:, None]
        actual = modulated_layer_norm(states, scale, shift, 1e-6)
    upstream = torch.randn_like(ref)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(torch.autograd.grad(actual, states, upstream)[0], torch.autograd.grad(ref, states, upstream)[0])


def test_qwen_native_block_matches_diffusers_with_attention_mask(mlu):
    from copy import deepcopy

    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock

    base = QwenImageTransformerBlock(dim=128, num_attention_heads=2, attention_head_dim=64).to(mlu, torch.bfloat16).requires_grad_(False)
    candidate = deepcopy(base)
    configure(SimpleNamespace(transformer_blocks=[candidate]), {"complex_rope", "adaptive_layer_norm"})
    image, text, emb = (torch.randn(shape, device=mlu, dtype=torch.bfloat16) for shape in ((1, 33, 128), (1, 8, 128), (1, 128)))
    image.requires_grad_()
    text.requires_grad_()
    mask = torch.ones(1, 1, 1, 41, device=mlu, dtype=torch.bool)
    mask[..., :2] = False
    angles = [torch.randn(n, 32) for n in (33, 8)]
    frequencies = tuple(torch.polar(torch.ones_like(a), a).to(mlu) for a in angles)
    with torch.autocast("mlu", torch.bfloat16):
        expected, actual = (block(image, text, None, emb, frequencies, {"attention_mask": mask}) for block in (base, candidate))
    upstream = tuple(torch.randn_like(v) for v in expected)
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.003)
    torch.testing.assert_close(torch.autograd.grad(actual, (image, text), upstream), torch.autograd.grad(expected, (image, text), upstream), rtol=0.008, atol=0.003)


@pytest.mark.parametrize("width", [128, 3840])
def test_mlu_rms_norm_matches_frozen_diffusers_norm(mlu, width):
    from copy import deepcopy

    from diffusers.models.normalization import RMSNorm

    from lightx2v_train.runtime.ops.fusion.mlu.normalization import enable_rms_norm

    base = RMSNorm(width, eps=1e-5).to(mlu, torch.bfloat16).requires_grad_(False)
    base.weight.copy_(torch.randn_like(base.weight))
    candidate = deepcopy(base)
    enable_rms_norm([candidate])
    states = torch.randn(1, 33, width, device=mlu, dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(states)
    with torch.autocast("mlu", torch.bfloat16):
        expected, actual = base(states), candidate(states)
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(actual, states, upstream)[0], torch.autograd.grad(expected, states, upstream)[0], rtol=0.008, atol=1e-5)
