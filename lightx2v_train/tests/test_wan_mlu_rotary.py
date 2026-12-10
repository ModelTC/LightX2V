"""Wan training rotary table layout, dispatch and MLU gradient parity."""

import sys
from math import prod
from types import SimpleNamespace

import pytest
import torch

from lightx2v_train.runtime.ops.fusion import dispatch
from lightx2v_train.runtime.ops.fusion.mlu.models.wan_t2v import apply_rotary_qk, build_rotary_table, prepare_rotary
from lightx2v_train.runtime.ops.rope import apply_rotary_pairs, rope_apply_real


def make_freqs(length, head_dim, device="cpu"):
    angles = torch.randn(length, head_dim // 2, device=device)
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


def test_rotary_table_matches_three_axis_eager_layout():
    grid = (3, 4, 5)
    seq_len = prod(grid)
    freqs = make_freqs(max(grid), 16)
    table = build_rotary_table(freqs, grid)
    x = torch.randn(1, seq_len + 7, 2, 16, dtype=torch.bfloat16)
    pairs = torch.stack((table.cos[..., ::2], table.sin[..., ::2]), dim=-1).unsqueeze(1)
    expected = rope_apply_real(x, torch.tensor([grid]), freqs)
    rotated = apply_rotary_pairs(x[:, :seq_len], pairs)
    actual = torch.cat((rotated, x[:, seq_len:]), dim=1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_unavailable_mlu_path_keeps_eager_padding_and_distinct_grids():
    grids = torch.tensor([[1, 3, 5], [2, 3, 4]])
    freqs = make_freqs(5, 16)
    q, k = torch.randn(2, 2, 24, 2, 16, dtype=torch.bfloat16).unbind()
    assert prepare_rotary(freqs, grids) is freqs
    expected = tuple(rope_apply_real(x, grids, freqs) for x in (q, k))
    actual = apply_rotary_qk(q, k, grids, freqs, eager=rope_apply_real)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual[0][0, 15:], q[0, 15:], rtol=0, atol=0)


@pytest.mark.parametrize("train_type", ["lora", "full"])
@pytest.mark.parametrize("backend", ["cambricon_mlu", "metax_cuda"])
@pytest.mark.parametrize("model_name", ["wan_t2v", "wan_t2v_14b"])
def test_rotary_qk_only_installs_on_mlu(monkeypatch, train_type, backend, model_name):
    monkeypatch.setitem(sys.modules, "torch_mlu_ops", SimpleNamespace(apply_rotary=object()))
    monkeypatch.setattr(dispatch, "get_backend", lambda: SimpleNamespace(name=backend))
    attention = SimpleNamespace()
    model = SimpleNamespace(blocks=[SimpleNamespace(self_attn=attention)])
    config = {"model": {"name": model_name}, "runtime": {"ops": {"fusion": {"mlu": ["rotary_qk"]}}}, "training": {"train_type": train_type}}
    dispatch.apply_training_fusions(model, config)
    if backend == "cambricon_mlu":
        assert model.rope_prepare is prepare_rotary
        assert attention.rope_apply_qk is apply_rotary_qk
    else:
        assert not hasattr(model, "rope_prepare")
        assert not hasattr(attention, "rope_apply_qk")


@pytest.mark.parametrize("model_name", ["wan_t2v", "wan_t2v_14b"])
def test_metax_legacy_video_qk_rope_installs_through_dispatch(monkeypatch, model_name):
    monkeypatch.setattr(dispatch, "get_backend", lambda: SimpleNamespace(name="metax_cuda"))
    model = SimpleNamespace()
    installed = []

    def load_adapter(name, package):
        assert name == ".metax.models.wan_t2v"
        assert package == dispatch.__package__

        def configure(transformer, features):
            assert transformer is model
            installed.append(features)

        return SimpleNamespace(configure=configure)

    monkeypatch.setattr(dispatch, "import_module", load_adapter)
    config = {"model": {"name": model_name}, "runtime": {"ops": {"fused_video_qk_rope": True}}}
    dispatch.apply_training_fusions(model, config)
    assert installed == [frozenset({"video_qk_rope"})]


def test_wan_checkpoint_selection_sets_fields_on_wrapped_denoiser():
    from lightx2v_train.model_zoo.native.wan.modules.model import WanModel
    from lightx2v_train.model_zoo.wan.wan_t2v import WanT2VModel
    from lightx2v_train.runtime.ddp import LightX2VDistributedDataParallel

    denoiser = WanModel(dim=32, ffn_dim=64, freq_dim=16, text_dim=16, num_heads=2, num_layers=3)
    wrapper = LightX2VDistributedDataParallel.__new__(LightX2VDistributedDataParallel)
    torch.nn.Module.__init__(wrapper)
    wrapper.module = denoiser
    model = SimpleNamespace(
        config={"training": {"gradient_checkpointing_blocks": [0, 2], "gradient_checkpointing_save_attention_blocks": [2]}},
        denoiser_module=lambda: wrapper,
    )

    WanT2VModel.enable_gradient_checkpointing(model)

    assert denoiser.gradient_checkpointing
    assert denoiser.gradient_checkpointing_blocks == frozenset({0, 2})
    assert denoiser.gradient_checkpointing_save_attention_blocks == frozenset({2})


def test_rotary_qk_mlu_matches_wan_at_training_resolution():
    pytest.importorskip("torch_mlu")
    pytest.importorskip("torch_mlu_ops")
    if not torch.mlu.is_available():
        pytest.skip("requires a Cambricon MLU")
    torch.manual_seed(42)
    grid = (30, 34, 60)
    seq_len, heads, head_dim = prod(grid), 12, 128
    grid_sizes = torch.tensor([grid])
    freqs = make_freqs(max(grid), head_dim).to("mlu")
    table = prepare_rotary(freqs, grid_sizes)
    assert table is not freqs
    shape = (1, seq_len + 7, heads, head_dim)
    q, k = (torch.randn(shape, device="mlu", dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    incoming = tuple(torch.randn((1, heads, seq_len + 7, head_dim), device="mlu", dtype=torch.bfloat16).transpose(1, 2) for _ in range(2))
    expected = tuple(rope_apply_real(x, grid_sizes, freqs) for x in (q, k))
    actual = apply_rotary_qk(q, k, grid_sizes, table, eager=rope_apply_real)
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=1e-5)
    torch.testing.assert_close(actual[0][:, seq_len:], q[:, seq_len:], rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, (q, k), incoming), torch.autograd.grad(expected, (q, k), incoming), rtol=0.008, atol=1e-5)
