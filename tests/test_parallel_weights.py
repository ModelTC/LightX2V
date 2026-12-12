"""Small tensor checks for TP weight loading and SP head padding."""

import pytest
import torch

from lightx2v.models.networks.ltx2.model import LTX2Model
from lightx2v.models.networks.wan.infer.transformer_infer import WanTransformerInfer, tp_head_counts
from lightx2v.models.networks.wan.model import WanModel


@pytest.mark.parametrize("axis", ["seq_p_size", "cfg_p_size", "pp_size"])
def test_ltx2_rejects_mixed_tp_before_loading(axis):
    with pytest.raises(ValueError, match="single TP group"):
        LTX2Model("", {"parallel": {"tensor_p_size": 2, axis: 2}}, "cpu")


def test_ltx2_split_projections_and_biases():
    model = LTX2Model.__new__(LTX2Model)
    for key, shape, dim in (
        ("attn.to_gate_logits.bias", (8,), 0),
        ("attn.to_gate_logits.weight", (8, 4), 0),
        ("attn.to_q.weight", (8, 4), 0),
        ("attn.q_norm.weight", (8,), 0),
        ("attn.to_out.0.weight", (4, 8), 1),
        ("ff.net.0.proj.bias", (8,), 0),
        ("ff.net.2.weight", (4, 8), 1),
    ):
        weight = torch.randn(shape)
        parts = model._split_weight_for_tp(key, weight, 2)
        assert len(parts) == 2
        assert torch.equal(torch.cat(parts, dim=dim), weight)
    assert model._split_weight_for_tp("attn.to_out.0.bias", torch.ones(4), 2) is None
    with pytest.raises(ValueError, match="Cannot split"):
        model._split_weight_for_tp("attn.to_k.weight", torch.ones(5, 4), 2)


def test_wan_dummy_weights_only_allocate_local_shards():
    model = WanModel.__new__(WanModel)
    model.config = {"num_heads": 12, "dim": 48, "parallel": {"wan_uneven_attention_heads": True}}
    model.use_tp = True
    model.tp_size = 8
    assert tp_head_counts(12, 8) == (2, 2, 2, 2, 1, 1, 1, 1)
    state = torch.get_rng_state()
    for rank in range(8):
        model.tp_rank = rank
        width = 8 if rank < 4 else 4
        for key, shape, expected in (
            ("self_attn.q.weight", (48, 48), (width, 48)),
            ("self_attn.q.bias", (48,), (width,)),
            ("cross_attn.o.weight", (48, 48), (48, width)),
            ("ffn.0.weight", (96, 48), (12, 48)),
        ):
            shard = model._make_dummy_weight(f"blocks.0.{key}", shape, torch.float32, "cpu")
            assert shard.shape == expected
            assert shard.untyped_storage().nbytes() == shard.numel() * shard.element_size()
    assert torch.equal(state, torch.get_rng_state())
    assert model._make_dummy_weight("blocks.0.self_attn.o.bias", (48,), torch.float32, "cpu").shape == (48,)


@pytest.mark.parametrize("padding", [0, 2])
def test_wan_sp_head_padding_round_trip(padding):
    infer = WanTransformerInfer.__new__(WanTransformerInfer)
    infer.num_heads, infer.head_dim, infer.seq_p_head_padding = 6, 4, padding
    q = torch.randn(3, 6, 4)
    for tensor in infer._pad_sp_attention_heads(q, q, q):
        assert tensor.shape == (3, 6 + padding, 4)
        assert not tensor[:, 6:].count_nonzero()
        output = infer._trim_sp_attention_heads(tensor.flatten(1))
        assert output.is_contiguous() and torch.equal(output, q.flatten(1))
