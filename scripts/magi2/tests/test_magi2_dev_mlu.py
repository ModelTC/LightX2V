# SPDX-License-Identifier: Apache-2.0
"""Single-MLU BF16 kernel checks. Select one card with MLU_VISIBLE_DEVICES.

Run from the LightX2V root with `python -m pytest -rs -s scripts/magi2/tests/test_magi2_dev_mlu.py`.
Only a single MoE head is instantiated. No checkpoint is needed.
"""

import os
from pathlib import Path

import pytest
import torch

from lightx2v.models.networks.magi2_dev import transformer as ops


@pytest.fixture(scope="module")
def mlu():
    pytest.importorskip("torch_mlu", reason="The MLU extension is not installed")
    if not torch.mlu.is_available():
        pytest.skip("No MLU visible to this process")
    import torch_mlu_ops

    device = torch.device("mlu", torch.mlu.current_device())
    yield device, torch_mlu_ops
    print(f"Peak MLU memory reserved: {torch.mlu.max_memory_reserved(device) / 2**30:.3f} GiB")


def _check_bf16(actual, expected):
    assert actual.dtype == expected.dtype == torch.bfloat16
    error = (actual.float() - expected.float()).abs()
    print(f"max_abs={error.max().item():.6g} mean_abs={error.mean().item():.6g}")
    torch.testing.assert_close(actual, expected, atol=0.016, rtol=0.01)
    assert error.mean() < 1e-3


@pytest.mark.parametrize("rows,heads,kv_heads", [(257, 8, 1), (37, 16, 2)])
@torch.no_grad()
def test_flash_gqa_sinks(mlu, rows, heads, kv_heads):
    device, kernels = mlu
    rng = torch.Generator().manual_seed(11)
    q = torch.randn(rows, heads, 128, dtype=torch.bfloat16, generator=rng)
    k, v = torch.randn(2, rows, kv_heads, 128, dtype=torch.bfloat16, generator=rng)
    sinks = torch.linspace(-10, 12, heads)
    # Match upstream's BF16 rounding before scaling by the non-sink probability.
    key, value = (t.transpose(0, 1).float().repeat_interleave(heads // kv_heads, 0) for t in (k, v))
    logits = (q.transpose(0, 1).float() @ key.transpose(1, 2)) * (128**-0.5)
    base = (logits.softmax(-1) @ value).transpose(0, 1).bfloat16()
    scale = torch.sigmoid(logits.logsumexp(-1).T - sinks)
    expected = (base.float() * scale.unsqueeze(-1)).bfloat16()
    # Direct call so a fallback cannot silently pass a kernel test.
    actual = ops._flash_attention(kernels, *(t.to(device) for t in (q, k, v, sinks)))
    _check_bf16(actual.cpu(), expected)


@torch.no_grad()
def test_grouped_experts_one_full_head(mlu, monkeypatch):
    device, kernels = mlu
    root = Path(os.environ.get("MAGI2_NATIVE_ROOT", Path(__file__).resolve().parents[4] / "MAGI-2-main"))
    if not (root / "inference/model/magi2.py").is_file():
        pytest.skip("Set MAGI2_NATIVE_ROOT to the upstream MAGI-2 code directory")
    monkeypatch.syspath_prepend(str(root))
    from inference.model import magi2

    rng = torch.Generator().manual_seed(11)
    cfg = magi2.MoEConfig(num_heads=1, num_experts=256, top_k=8, expert_intermediate_size=2048)
    moe = magi2.MultiHeadMoE(512, cfg)
    for param in moe.parameters():
        param.normal_(std=0.025, generator=rng)
    x = torch.randn(19, 1, 512, dtype=torch.bfloat16, generator=rng)
    probs, ids = moe._route(x)
    expected = moe._experts(x, probs, ids)
    # Exercise a complete chunk plus a short tail with the same expert weights.
    actual = ops._grouped_experts(kernels, moe.to(device), x.to(device), probs.to(device), ids.to(device), chunk_size=16)
    _check_bf16(actual.cpu(), expected)
