"""Check Qwen-Image-2.1 layout and projection contracts with CPU tensors."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setenv("SKIP_PLATFORM_CHECK", "1")
    from lightx2v_platform.ops.utils import amd_rocm

    return amd_rocm


@pytest.fixture
def gfx1151(rocm, monkeypatch):
    monkeypatch.setattr(rocm, "is_windows_gfx1151", lambda device: True)


def test_device_selection(rocm, monkeypatch):
    monkeypatch.setattr(rocm, "PLATFORM", "amd_rocm")
    monkeypatch.setattr(rocm, "sys", SimpleNamespace(platform="win32"))
    devices = [SimpleNamespace(gcnArchName=arch) for arch in ("gfx1100", "gfx1151:sramecc-")]
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: devices[device.index])
    assert not rocm.is_windows_gfx1151(torch.device("cpu"))
    assert not rocm.is_windows_gfx1151(torch.device("cuda:0"))
    assert rocm.is_windows_gfx1151(torch.device("cuda:1"))
    rocm.sys.platform = "linux"
    assert not rocm.is_windows_gfx1151(torch.device("cuda:1"))


@pytest.mark.parametrize(
    "backend,tokens,flash,head_major",
    [("torch_sdpa", 3072, True, True), ("torch_sdpa", 3071, True, False), ("torch_sdpa", 4096, False, False), ("torch_sdpa_mps", 4096, True, False)],
)
def test_denoising_kv_layout(gfx1151, monkeypatch, backend, tokens, flash, head_major):
    from lightx2v.models.networks.qwen_image_21.infer.transformer_infer import QwenImage21TransformerInfer
    from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER

    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: flash)
    infer = QwenImage21TransformerInfer(dict(num_attention_heads=2, attention_head_dim=128, attn_type=backend, modulate_type="torch"))
    q, k, v = torch.randn(3, tokens, 2, 128, dtype=torch.bfloat16)
    pk, pv = torch.randn(2, 7, 2, 128, dtype=torch.bfloat16)
    infer._qkv = lambda *args: (q, k, v)
    infer._finish_block = lambda block, x, attention, modulation: attention
    block = SimpleNamespace(attention=ATTN_WEIGHT_REGISTER[backend]())
    sdpa = Mock(return_value=q.transpose(0, 1).unsqueeze(0))
    monkeypatch.setattr(F, "scaled_dot_product_attention", sdpa)
    state = SimpleNamespace(hidden_states=q.flatten(1), modulation=torch.zeros(4), rotary=None, rotary_positions=None)
    cache = SimpleNamespace(is_ready=lambda: True, k_cache=lambda i: pk, v_cache=lambda i: pv)
    infer.infer(SimpleNamespace(blocks=[block]), state, cache)
    _, key, value = sdpa.call_args.args
    for result, prefix, current in ((key, pk, k), (value, pv, v)):
        assert torch.equal(result[0].transpose(0, 1), torch.cat((prefix, current)))
        assert result.is_contiguous() == head_major


@pytest.mark.parametrize("width", [2, 4])
def test_vision_projection_uses_effective_weights(gfx1151, monkeypatch, width):
    from lightx2v.models.input_encoders.hf.qwen_image_21.qwen3vl import Qwen3VLPatchEmbed

    patch = Qwen3VLPatchEmbed("vision", dict(temporal_patch_size=2, patch_size=2))
    patch.weight = (torch.arange(24) % 5).to(torch.bfloat16).view(3, 1, 2, 2, 2)
    patch.bias = torch.arange(3, dtype=torch.bfloat16)
    patch.weight_diff = torch.ones_like(patch.weight)
    patch.bias_diff = torch.ones_like(patch.bias)
    pixels = (torch.arange(131 * 4 * width) % 7).to(torch.bfloat16).view(131, 1, 2, 2, width)
    expected = F.conv3d(pixels.float(), (patch.weight + patch.weight_diff).float(), (patch.bias + patch.bias_diff).float(), stride=patch.stride)
    linear = Mock(wraps=F.linear)
    monkeypatch.setattr(F, "linear", linear)
    assert torch.equal(patch.apply(pixels), expected.bfloat16())
    assert [call.args[0].size(0) for call in linear.call_args_list] == ([128, 3] if width == 2 else [])
