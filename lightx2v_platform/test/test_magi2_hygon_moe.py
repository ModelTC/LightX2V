# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the BF16 MAGI-2 expert projections. Set SKIP_PLATFORM_CHECK=1."""

import pytest
import torch
import torch.nn.functional as F

from lightx2v_platform.ops.moe.hygon_dcu import magi2


def _interleaved_swiglu(x):
    gate, up = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    gate = gate.clamp(max=7)
    return (gate * (gate * 1.702).sigmoid() * (up.clamp(-7, 7) + 1)).to(x.dtype)


@pytest.mark.parametrize("counts", [[0] * 4, [7, 0, 8, 1, 0], [129, 137, 11, 127], [1, 0, 8201, 3], [4] * 35])
def test_batched_experts_restore_route_order(counts):
    generator = torch.Generator().manual_seed(42)

    def weight(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.bfloat16)

    hidden, intermediate = 16, 24
    rows = weight(sum(counts), hidden)
    ids = torch.arange(len(counts)).repeat_interleave(torch.tensor(counts))
    gate, up = (weight(len(counts), intermediate, hidden) for _ in range(2))
    down = weight(len(counts), hidden, intermediate)
    w13 = torch.stack((gate, up), dim=2).flatten(1, 2)

    expected = []
    for i, chunk in enumerate(rows.split(counts)):
        g = F.linear(chunk, gate[i]).float().clamp(max=7)
        u = F.linear(chunk, up[i]).float().clamp(-7, 7)
        activated = (g * torch.sigmoid(1.702 * g) * (u + 1)).bfloat16()
        expected.append(F.linear(activated, down[i]))

    result = magi2.batched_experts(rows, ids, counts, w13, down, _interleaved_swiglu)
    torch.testing.assert_close(result, torch.cat(expected), rtol=0, atol=0)


def test_skewed_routing_workspace_bounds():
    counts = [0, 3 * magi2._MAX_ROWS + 1] + [1] * 128 + [1000] * 22
    batches, _, length = magi2._plan(counts)
    for _, height, group in batches:
        assert 0 < len(group) <= magi2._MAX_EXPERTS
        assert height * len(group) <= magi2._MAX_ROWS
    assert sum(height * len(group) for _, height, group in batches) == length
