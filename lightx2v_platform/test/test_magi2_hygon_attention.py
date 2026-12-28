# SPDX-License-Identifier: Apache-2.0
"""CPU checks for MAGI-2 FlashAttention and local rank binding. Set SKIP_PLATFORM_CHECK=1."""

import pytest
import torch

from lightx2v_platform.base.hygon_dcu import HygonDcuDevice
from lightx2v_platform.ops.attn.hygon_dcu import flash_attn


def test_local_rank_before_rccl(monkeypatch):
    calls = []
    monkeypatch.setenv("RANK", "11")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: calls.append(index))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.distributed, "init_process_group", lambda backend: calls.append(backend))
    HygonDcuDevice.init_parallel_env()
    assert calls == [3, "nccl"]


@pytest.mark.parametrize("kv_heads", [1, 2])
def test_flash_attention_lse_for_sinks(monkeypatch, kv_heads):
    # Each of eight sequence ranks owns eight query heads and one KV head.
    generator = torch.Generator().manual_seed(42)
    q, k, v = [torch.randn(9, h, 128, generator=generator) for h in (8, kv_heads, kv_heads)]
    scale = 0.07
    sinks = torch.linspace(-6, 6, 8)

    def flash(q, k, v, *, softmax_scale, return_attn_probs):
        assert return_attn_probs
        repeats = q.shape[2] // k.shape[2]
        logits = torch.einsum("bthd,bshd->bhts", q, k.repeat_interleave(repeats, 2)) * softmax_scale
        out = torch.einsum("bhts,bshd->bthd", logits.softmax(-1), v.repeat_interleave(repeats, 2))
        return out, logits.logsumexp(-1), None

    monkeypatch.setattr(flash_attn, "flash_attn_func", flash)
    out, lse = flash_attn.FlashAttnHygonDcu.apply_with_lse(q, k, v, scale)
    corrected = out.view_as(q) * torch.sigmoid(lse - sinks).unsqueeze(-1)

    # Explicit softmax with a virtual key whose value is zero.
    scores = torch.einsum("thd,shd->ths", q, k.repeat_interleave(8 // kv_heads, 1)) * scale
    with_sink = torch.cat([scores, sinks[None, :, None].expand(9, -1, 1)], dim=-1)
    expected = torch.einsum("ths,shd->thd", with_sink.softmax(-1)[..., :-1], v.repeat_interleave(8 // kv_heads, 1))
    torch.testing.assert_close(corrected, expected)


def test_missing_lse_selects_reference(monkeypatch):
    q = torch.zeros(5, 8, 128)
    kv = torch.zeros(5, 1, 128)
    for kernel in (None, lambda *args, **kwargs: q, lambda *args, **kwargs: (q, torch.zeros(1, 5, 8))):
        monkeypatch.setattr(flash_attn, "flash_attn_func", kernel)
        assert flash_attn.FlashAttnHygonDcu.apply_with_lse(q, kv, kv) is None
