from types import SimpleNamespace

import pytest
import torch

from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight
from lightx2v.models.networks.wan.infer.tbdub.transformer_infer import TBDubTransformerInfer


@pytest.mark.parametrize("frames,spatial_tokens,ranks", [(20, 4, 1), (20, 4, 8), (3, 8, 8), (3, 4, 3)])
def test_condition_local_target_matches_full_sequence(frames, spatial_tokens, ranks):
    torch.manual_seed(42)
    infer = object.__new__(TBDubTransformerInfer)
    infer.num_heads, infer.head_dim = 2, 4
    infer.infer_dtype = infer.sensitive_layer_dtype = torch.float32
    infer.has_image_context = infer.clean_cuda_cache = False
    context = torch.randn(5, 8)
    audio = torch.randn(frames, 3, 8)
    target_tokens = frames * spatial_tokens
    x = torch.randn(2 * target_tokens, 8)
    identity = SimpleNamespace(apply=lambda tensor: tensor)
    attn = TorchSDPAWeight()
    phase = SimpleNamespace(
        norm3=identity,
        cross_attn_q=identity,
        cross_attn_norm_q=identity,
        cross_attn_k=identity,
        cross_attn_norm_k=identity,
        cross_attn_v=identity,
        cross_attn_o=identity,
        cross_attn_1=attn,
        norm4=identity,
        audio_q=identity,
        audio_norm_q=identity,
        audio_k=identity,
        audio_norm_k=identity,
        audio_v=identity,
        audio_o=identity,
        audio_attn=attn,
    )
    infer.cross_attn_cu_seqlens_q = torch.tensor([0, target_tokens], dtype=torch.int32)
    infer.cross_attn_cu_seqlens_kv = torch.tensor([0, len(context)], dtype=torch.int32)
    target, text = infer.infer_cross_attn(phase, x[target_tokens:], context, None, None)
    target = target + text
    expected = torch.cat((x[:target_tokens], target + infer.infer_audio_cross_attn(phase, target, audio)))

    chunks = []
    for rank, shard in enumerate(x.chunk(ranks)):
        args = {"target_tokens": target_tokens, "token_start": rank * len(shard), "audio_embedding": audio}
        chunks.append(infer.condition_local_target(phase, shard, SimpleNamespace(context=context, adapter_args=args)))
    actual = torch.cat(chunks)
    assert torch.equal(actual[:target_tokens], x[:target_tokens])
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
