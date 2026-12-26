# SPDX-License-Identifier: Apache-2.0
"""CPU checks for MAGI-2 Dev. No checkpoints or accelerator are needed."""

import os
from pathlib import Path

import pytest
import torch

from lightx2v.models.networks.magi2_dev import transformer as ops


@pytest.mark.parametrize("heads,kv_heads", [(8, 1), (16, 2), (4, 4)])
def test_attention_with_sinks(heads, kv_heads):
    rng = torch.Generator().manual_seed(42)
    rows, valid, dim = 17, 13, 128
    q = torch.randn(rows, heads, dim, generator=rng)
    k, v = torch.randn(2, rows, kv_heads, dim, generator=rng)
    sinks = torch.linspace(-20, 20, heads)
    # Include the sink as a real logit whose corresponding value is zero.
    query = q[:valid].transpose(0, 1)
    key, value = (t[:valid].transpose(0, 1).repeat_interleave(heads // kv_heads, 0) for t in (k, v))
    logits = (query @ key.transpose(1, 2)) / dim**0.5
    all_logits = torch.cat((logits, sinks[:, None, None].expand(-1, valid, 1)), dim=-1)
    expected = (all_logits.softmax(-1)[..., :-1] @ value).transpose(0, 1)

    for t in (q, k, v):
        t[valid:] = torch.nan
    actual = ops.attention_with_sinks(q, k, v, sinks, valid)
    torch.testing.assert_close(actual[:valid], expected)
    assert not actual[valid:].count_nonzero()
    assert not ops.attention_with_sinks(q, k, v, sinks, 0).count_nonzero()
    tiled = ops._streaming_attention(q[:valid], k[:valid], v[:valid], sinks, query_block=5, key_block=3)
    torch.testing.assert_close(tiled, expected)


class _CPUGroupOps:
    """Emulate the three torch_mlu_ops grouping primitives with CPU tensors."""

    @staticmethod
    def moe_gen_idx(ids, experts):
        assert ids.dtype == torch.int32
        order = ids.flatten().argsort(stable=True)
        counts = torch.bincount(ids.flatten(), minlength=experts)
        return (order // ids.shape[1]).int(), order.argsort().int(), counts.int(), None

    @staticmethod
    def group_gemm(x, weight, counts, expand, c, alpha, beta, max_rows):
        assert counts.max() <= max_rows
        if expand is not None:
            x = x[expand]
        groups = x.split(counts.tolist())
        return torch.cat([rows @ w.T for rows, w in zip(groups, weight, strict=True)])

    @staticmethod
    def moe_combine_result(x, probs, combine, residual, offsets, start, experts):
        gathered = x[combine].float().view(*probs.shape, -1)
        return (gathered * probs.unsqueeze(-1)).sum(dim=1).to(x.dtype)


@pytest.mark.parametrize("heads", [16, 15])
@torch.no_grad()
def test_grouped_moe(monkeypatch, heads):
    root = Path(os.environ.get("MAGI2_NATIVE_ROOT", Path(__file__).resolve().parents[4] / "MAGI-2-main"))
    if not (root / "inference/model/magi2.py").is_file():
        pytest.skip("Set MAGI2_NATIVE_ROOT to the upstream MAGI-2 code directory")
    monkeypatch.syspath_prepend(str(root))
    from inference.model import magi2

    # Last rank owns two local heads, one of which is padding for 15 heads.
    monkeypatch.setattr(magi2.parallel, "world_size", lambda: 8)
    monkeypatch.setattr(magi2.parallel, "rank", lambda: 7)
    cfg = magi2.MoEConfig(num_heads=heads, num_experts=16, top_k=8, expert_intermediate_size=16)
    moe = magi2.MultiHeadMoE(heads * 8, cfg)
    rng = torch.Generator().manual_seed(1234)
    for param in moe.parameters():
        param.normal_(std=0.2, generator=rng)
    x = torch.randn(13, moe.local_heads, 8, dtype=torch.bfloat16, generator=rng)
    probs, ids = moe._route(x)
    expected = moe._experts(x, probs, ids)
    actual = ops._grouped_experts(_CPUGroupOps, moe, x, probs, ids, chunk_size=5)
    torch.testing.assert_close(actual, expected)
    if heads == 15:
        assert not actual[:, -1].count_nonzero()
