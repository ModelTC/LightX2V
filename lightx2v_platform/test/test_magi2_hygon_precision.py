# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 numerical regression tests for the DTK environment. No model weights required."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


def test_bw1000_reference_settings():
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs/magi2/platforms/hygon_bw1000/magi2_bw1000_8gpu_sp8_ep8_bf16.json").read_text())
    assert config["magi2_reference_precision"]
    # This is the temporal position scale in the reference checkpoint config.
    assert config["audio_latent_fps"] == 43.066


@pytest.fixture
def kernels(monkeypatch):
    pytest.importorskip("triton")
    from lightx2v.models.networks.magi2 import kernels

    monkeypatch.setattr(kernels, "_is_capturing", lambda: False)
    return kernels


@pytest.mark.parametrize("inference", [True, False])
def test_offloaded_weight_slot_is_refreshed(kernels, inference):
    from lightx2v.models.networks.magi2.model import Magi2Model

    model = Magi2Model.__new__(Magi2Model)
    model.device = torch.device("cpu")
    with torch.inference_mode(inference):
        with model._device_slot_ctx():
            slot = torch.ones(24, 128)
        assert torch.is_inference_mode_enabled() == inference
        assert not slot.is_inference()
        first_proj = kernels._get_v2_mhc_w_pad(slot, 1)
        first_gate = kernels.get_gate_bf16x3(slot)
        assert kernels._get_v2_mhc_w_pad(slot, 1) is first_proj
        assert kernels.get_gate_bf16x3(slot) is first_gate
        slot.copy_(torch.full_like(slot, 2.0))
        proj = kernels._get_v2_mhc_w_pad(slot, 1)
        gate = kernels.get_gate_bf16x3(slot)
        torch.testing.assert_close(proj[0][0, :, :24].T.float(), slot)
        torch.testing.assert_close(gate if gate is slot else gate.float().sum(0), slot)


def test_resident_weights_reuse_conversions_outside_graph_capture(kernels, monkeypatch):
    from lightx2v_platform.base.global_var import PLATFORM

    with torch.inference_mode():
        weight = torch.ones(24, 128)
        gate = kernels.get_gate_bf16x3(weight)
        projection = kernels._get_v2_mhc_w_pad(weight, 1)
        assert kernels.get_gate_bf16x3(weight) is gate
        assert kernels._get_v2_mhc_w_pad(weight, 1) is projection
        monkeypatch.setattr(kernels, "_is_capturing", lambda: True)
        assert kernels._get_v2_mhc_w_pad(weight, 1) is not projection
        if PLATFORM == "cuda":
            assert gate.shape == (3, *weight.shape)
            assert kernels.get_gate_bf16x3(weight) is not gate
        elif PLATFORM == "hygon_dcu":
            assert gate is weight


def test_shared_expert_sum_before_routed(kernels):
    routed, shared, specific = torch.tensor([256, 1, -256], dtype=torch.bfloat16).unbind()
    assert kernels.combine_moe_outputs(routed, shared, specific, shared_first=True).item() == 1
    assert kernels.combine_moe_outputs(routed, shared, specific, shared_first=False).item() == 0


def test_routing_and_projection_match_unpacked_experts(kernels, monkeypatch):
    from lightx2v_platform.ops.magi2.hygon_dcu import kernels as hygon

    if kernels.get_gate_bf16x3 is not hygon.get_gate_bf16x3:
        monkeypatch.setattr(kernels, "get_gate_bf16x3", hygon.get_gate_bf16x3)
        monkeypatch.setattr(kernels, "magi2_mh_moe_ranked_op", hygon.magi2_mh_moe_ranked_op)
    rng = torch.Generator().manual_seed(42)
    rows, heads, dim, experts, hidden, top_k = 53, 2, 16, 16, 32, 8
    x = torch.randn(rows, heads, dim, generator=rng).bfloat16()
    gate = torch.randn(heads, experts, dim, generator=rng)
    bias = torch.randn(heads, experts, generator=rng) * 0.1
    gate_proj, up = [torch.randn(heads * experts, hidden, dim, generator=rng).bfloat16() for _ in range(2)]
    down = torch.randn(heads * experts, dim, hidden, generator=rng).bfloat16()
    w13 = torch.stack((gate_proj, up), dim=2).flatten(1, 2)
    result = kernels.magi2_mh_moe_ranked_op(x, kernels.get_gate_bf16x3(gate), gate, bias, w13, down, top_k, 5.16, True, "sigmoid", heads, experts, reference_precision=True)

    scores = torch.einsum("shd,hed->hse", x.float(), gate).sigmoid()
    ids = (scores + bias[:, None]).topk(top_k).indices
    weights = F.normalize(scores.gather(-1, ids), p=1, dim=-1) * 5.16
    expected = torch.zeros_like(x, dtype=torch.float32)
    for h in range(heads):
        for e in range(experts):
            i = h * experts + e
            token, position = torch.where(ids[h] == e)
            inputs = x[token, h]
            g = F.linear(inputs, gate_proj[i]).float().clamp(max=7)
            u = F.linear(inputs, up[i]).float().clamp(-7, 7)
            activated = (g * (1.702 * g).sigmoid() * (u + 1)).bfloat16()
            expected[token, h] += F.linear(activated, down[i]).float() * weights[h, token, position, None]
    torch.testing.assert_close(result, expected.bfloat16(), rtol=0, atol=0)

    # Also exercise the custom op used for dispatch/merge with both shared branches.
    tokens = x.flatten(1)
    width = tokens.shape[-1]
    merge = torch.eye(width, dtype=x.dtype)
    shared_up, specific_up = [torch.randn(width, hidden * 2, generator=rng).bfloat16() for _ in range(2)]
    shared_down, specific_down = [torch.randn(hidden, width, generator=rng).bfloat16() for _ in range(2)]
    merged = kernels.magi2_ep_moe_overlapped_op(
        tokens,
        tokens,
        torch.zeros(rows, dtype=torch.long),
        gate,
        bias,
        w13,
        down,
        merge,
        shared_up,
        shared_down,
        [specific_up],
        [specific_down],
        heads,
        heads,
        experts,
        top_k,
        5.16,
        True,
        "sigmoid",
        0,
        False,
        [],
        [],
        reference_precision=True,
    )
    shared = kernels.swiglu7_interleaved(tokens @ shared_up) @ shared_down
    specific = kernels.swiglu7_interleaved(tokens @ specific_up) @ specific_down
    torch.testing.assert_close(merged, expected.bfloat16().flatten(1) + (shared + specific), rtol=0, atol=0)


@pytest.mark.parametrize("reference", [True, False])
def test_latent_rounding_and_pixel_conversion(monkeypatch, reference):
    pytest.importorskip("triton")
    from lightx2v.models.video_encoders.hf.magi2.turbo_vae import Magi2TurboVAE

    # Capture the actual decoder input. No convolutions, pinned memory or GPU required.
    vae = Magi2TurboVAE.__new__(Magi2TurboVAE)
    torch.nn.Module.__init__(vae)
    vae.cpu_offload = False
    vae.temporal_compression_ratio = 4
    vae.decoder = torch.nn.Linear(1, 1, dtype=torch.bfloat16)
    vae.latents_std = torch.tensor(0.725)
    vae.latents_mean = torch.tensor(-0.21)
    grid = torch.linspace(-3.0, 3.0, 128).reshape(1, 1, 1, 1, -1)
    exact = (grid.bfloat16().float() / vae.latents_std.reciprocal() + vae.latents_mean).bfloat16()
    original = (grid * vae.latents_std + vae.latents_mean).bfloat16()
    assert not torch.equal(exact, original)

    def decode(z, *, is_first_chunk):
        torch.testing.assert_close(z, exact if reference else original, rtol=0, atol=0)
        return torch.zeros(1, 3, 1, 1, 1)

    monkeypatch.setattr(vae, "_pad_to_window_grid", lambda z: (z, 0))
    monkeypatch.setattr(vae, "_window_specs", lambda _: [(0, 1, True, 0, None)])
    monkeypatch.setattr(vae, "_call_decoder", decode)
    monkeypatch.setattr(vae, "_collect_frames", lambda chunks, *args, **kwargs: chunks[0])
    pixels = vae.decode_to_uint8(grid, parallel=False, reference_precision=reference)
    assert torch.all(pixels == (127 if reference else 128))


def test_pageable_turbo_vae_frame_collection():
    pytest.importorskip("triton")
    from lightx2v.models.video_encoders.hf.magi2.turbo_vae import Magi2TurboVAE

    vae = Magi2TurboVAE.__new__(Magi2TurboVAE)
    torch.nn.Module.__init__(vae)
    vae.pin_output = False
    vae._host_buf = None
    vae.temporal_compression_ratio = 4
    pixels = torch.arange(24, dtype=torch.uint8).reshape(8, 1, 1, 3)
    windows = [pixels[:2], pixels[2:]]
    shared = vae._collect_frames(windows, 4, 1, owned_output=False, repeat_last_frame=False)
    assert not shared.is_pinned() and torch.equal(shared, pixels[:4])
    owned = vae._collect_frames(windows, 4, 1, owned_output=True, repeat_last_frame=True)
    assert owned.data_ptr() != shared.data_ptr() and not owned.is_pinned()
    again = vae._collect_frames([pixels.flip(0)], 4, 1, owned_output=False, repeat_last_frame=False)
    assert again.data_ptr() == shared.data_ptr()
    assert torch.equal(owned, pixels[[0, 1, 2, 3, 3]])
